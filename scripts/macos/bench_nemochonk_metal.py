#!/usr/bin/env -S python3 -I
"""Benchmark NemoChonk-Nano on Apple Silicon with the same protocol as the RTX 3090 receipts in docs/receipts.

For each configuration a fresh llama-server starts through scripts/macos/run_nemochonk_metal.zsh with --no-warmup, then:

  short  the 3090 short prompt (merge overlapping intervals), greedy, seed 35028, 256 tokens, cache_prompt off.
         Request 1 is the cold run, the rest are warm. The output SHA-256 is compared with the 3090 hash of the
         same configuration (padded 6451aac6.., compact 0ddeec22.., compact + MTP-2 a3c17964..).
  pp4096 a 4096-token prompt, 128 generated tokens. The 3090 receipts do not record their 4096-token prompt, so
         this one is built deterministically from the repo's README and LICENSE, and its token SHA-256 is recorded.

Before the configurations, llama-bench measures pp512/tg128 with the compact state as a kernel-level baseline. A
server decode rate far below it means the machine was not in a steady state (a first pass right after downloading the
weights ran at half speed while the rerun did not), so each run records the ratio and power/load state around it.

Writes one JSON receipt and keeps each server log. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LAUNCHER = REPO / "scripts/macos/run_nemochonk_metal.zsh"

SHORT_PROMPT = "Write a Python function that merges overlapping closed intervals. Include tests.\n\ndef merge(intervals):\n"
SEED = 35028

# greedy output hashes of the same configurations on the RTX 3090 (docs/receipts/rtx3090_abc_mtp_receipt.json and
# rtx3090_arm_e_100tps_finisher_receipt.json)
CONFIGS = {
    "padded": {"gdp3": "padded", "draft": False,
               "ref_sha256": "6451aac6c09379f283aa2bea0f21193ff2daa61af5fb646ad27595fff2c81f50"},
    "compact": {"gdp3": "compact", "draft": False,
                "ref_sha256": "0ddeec22439e152d50d3da3d7cc522812427dc7c9bbfafd55de7ec278824f3e7"},
    "compact-mtp2": {"gdp3": "compact", "draft": True,
                     "ref_sha256": "a3c1796485c1b8a36f1dcf9cb4ddb3fe488540563a0ca344ac8fe0487b016779"},
}
# 3090 medians for the same protocol, for the comparison table (README and finisher receipt)
RTX3090 = {
    "padded": {"cold_decode_tps": 27.999},
    "compact": {"cold_decode_tps": 62.946},
    "compact-mtp2": {"cold_decode_tps": 93.091, "warm_decode_tps": 99.412,
                     "pp4096_prefill_tps": 576.388, "pp4096_tg128_tps": 107.916},
}


def redact(s: str) -> str:
    """Keep the user's home directory (and so their username) out of a receipt meant for publication."""
    home = str(Path.home())
    return s.replace(home, "~")


def sh(*cmd: str, stderr: bool = False, timeout: float = 60) -> str:
    """Run CMD and return its stdout (plus stderr when asked); empty on failure."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + (r.stderr if stderr else "")).strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def http(method: str, url: str, body: dict | None = None, timeout: float = 1800) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def power_state() -> dict:
    """Power source, adapter wattage, battery level and load average: what a throttled run would differ in."""
    batt = sh("pmset", "-g", "batt")
    src = re.search(r"'([^']+)'", batt)
    pct = re.search(r"(\d+)%", batt)
    watts = re.search(r"Wattage\s*=\s*(\d+)W", sh("pmset", "-g", "ac"))
    return {
        "power_source": src.group(1) if src else None,
        "adapter_watts": int(watts.group(1)) if watts else None,
        "battery_pct": int(pct.group(1)) if pct else None,
        "loadavg_1m": round(os.getloadavg()[0], 2),
    }


def host_info(bin_dir: Path) -> dict:
    gpu = sh("system_profiler", "SPDisplaysDataType")
    cores = re.search(r"Total Number of Cores:\s*(\d+)", gpu)
    return {
        "chip": sh("sysctl", "-n", "machdep.cpu.brand_string"),
        "gpu_cores": int(cores.group(1)) if cores else None,
        "memory_gib": int(sh("sysctl", "-n", "hw.memsize") or 0) / 2**30,
        "perf_cores": int(sh("sysctl", "-n", "hw.perflevel0.physicalcpu") or 0),
        "macos": f"{sh('sw_vers', '-productVersion')} ({sh('sw_vers', '-buildVersion')})",
        "iogpu_wired_limit_mb": int(sh("sysctl", "-n", "iogpu.wired_limit_mb") or 0),
        **power_state(),
        "thermal": sh("pmset", "-g", "therm"),
        # llama-server prints its version on stderr
        "llama_server_version": redact(sh(str(bin_dir / "llama-server"), "--version", stderr=True)),
    }


class Server:
    """llama-server started through the launcher, its log captured, its process group stopped on exit."""

    def __init__(self, name: str, cfg: dict, port: int, log: Path, model: Path, draft: Path):
        self.cmd = [str(LAUNCHER), "--gdp3", cfg["gdp3"], "--port", str(port), "--model", str(model)]
        self.cmd += ["--draft", str(draft)] if cfg["draft"] else ["--no-draft"]
        # -lv 4 so the log carries the buffer sizes the receipt records
        self.cmd += ["--", "--no-warmup", "--temp", "0", "--seed", str(SEED), "-n", "256", "-lv", "4"]
        self.url = f"http://127.0.0.1:{port}"
        self.log = log
        self.name = name
        self.peak_rss_kib = 0
        self._stop = threading.Event()

    def __enter__(self) -> "Server":
        self._logf = self.log.open("w")
        t0 = time.monotonic()
        self.proc = subprocess.Popen(self.cmd, stdout=self._logf, stderr=subprocess.STDOUT, start_new_session=True)
        threading.Thread(target=self._sample_rss, daemon=True).start()
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"{self.name}: llama-server exited during load, see {self.log}")
            try:
                if http("GET", f"{self.url}/health", timeout=5).get("status") == "ok":
                    break
            except (urllib.error.URLError, ConnectionError, TimeoutError, json.JSONDecodeError):
                pass
            if time.monotonic() - t0 > 1800:
                raise RuntimeError(f"{self.name}: not healthy after 1800 s")
            time.sleep(2)
        self.load_s = time.monotonic() - t0
        return self

    def _sample_rss(self) -> None:
        # the server is exec'd by the launcher, so the launcher's pid is the server's pid
        while not self._stop.wait(1.0):
            out = sh("ps", "-o", "rss=", "-p", str(self.proc.pid))
            if out.isdigit():
                self.peak_rss_kib = max(self.peak_rss_kib, int(out))

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        self._logf.close()

    def complete(self, prompt, n_predict: int) -> dict:
        r = http("POST", f"{self.url}/completion", {
            "prompt": prompt, "n_predict": n_predict, "temperature": 0, "seed": SEED, "cache_prompt": False,
        })
        t = r.get("timings", {})
        content = r.get("content", "")
        dn, da = t.get("draft_n", 0) or 0, t.get("draft_n_accepted", 0) or 0
        return {
            "prompt_n": t.get("prompt_n"),
            "prefill_tps": t.get("prompt_per_second"),
            "predicted_n": t.get("predicted_n"),
            "decode_tps": t.get("predicted_per_second"),
            "draft_n": dn,
            "draft_n_accepted": da,
            "acceptance_rate_pct": 100.0*da/dn if dn else None,
            "output_sha256": hashlib.sha256(content.encode()).hexdigest(),
        }


def build_pp4096(server: Server) -> list[int]:
    text = "\n\n".join((REPO / f).read_text(encoding="utf-8-sig") for f in ("README.md", "LICENSE"))
    tokens: list[int] = []
    while len(tokens) < 4096:
        tokens += http("POST", f"{server.url}/tokenize", {"content": text})["tokens"]
    return tokens[:4096]


def log_signals(log: Path) -> dict:
    s = log.read_text(errors="replace")
    bufs = {}
    for m in re.finditer(r"(\S+)\s+(model|KV|compute|RS|output) buffer size\s*=\s*([\d.]+) MiB", s):
        key = f"{m.group(1)} {m.group(2)}"
        bufs[key] = bufs.get(key, 0.0) + float(m.group(3))
    return {
        "rollback_clamped_to_zero": "clamping to 0" in s,
        "gdp_on_cpu": bool(re.search(r"GATED_DELTA_PRODUCT.*CPU", s)),
        "buffers_mib": bufs,
        "log_sha256": hashlib.sha256(s.encode()).hexdigest(),
    }


def llama_bench_cmd(bin_dir: Path, model: Path) -> list[str]:
    threads = sh("sysctl", "-n", "hw.perflevel0.physicalcpu") or "8"
    return [str(bin_dir / "llama-bench"), "-m", str(model), "-ngl", "999", "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0",
            "-ub", "512", "-b", "512", "-t", threads, "-p", "512", "-n", "128", "-r", "3", "-o", "json"]


def llama_bench(cmd: list[str]) -> dict:
    """pp512 and tg128 with the compact state, the same KV and batch settings as the launcher."""
    env = {**os.environ, "LLAMA_NEMOCHONK_GDP3": "compact"}
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=1800)
    if r.returncode != 0:
        raise RuntimeError(f"llama-bench exited {r.returncode}: {r.stderr[-400:]}")
    out: dict = {"command": [redact(c) for c in cmd]}
    for row in json.loads(r.stdout):
        key = f"pp{row['n_prompt']}" if row["n_gen"] == 0 else f"tg{row['n_gen']}"
        out[f"{key}_tps"] = row["avg_ts"]
        out[f"{key}_stddev"] = row["stddev_ts"]
    return out


def run_config(name: str, cfg: dict, args, logs: Path, tokens_cache: dict, baseline: dict | None = None) -> dict:
    log = logs / f"{name}.log"
    res: dict = {"config": name, "gdp3": cfg["gdp3"], "draft": cfg["draft"], "log": log.name,
                 "state_before": power_state()}
    print(f"[bench] {name}: starting", file=sys.stderr)
    with Server(name, cfg, args.port, log, args.model, args.draft) as srv:
        res["command"] = [redact(c) for c in srv.cmd]
        res["load_s"] = srv.load_s
        short = [srv.complete(SHORT_PROMPT, 256) for _ in range(args.samples)]
        res["short"] = short
        res["cold_decode_tps"] = short[0]["decode_tps"]
        res["warm_decode_tps"] = statistics.median(r["decode_tps"] for r in short[1:]) if len(short) > 1 else None
        res["cold_prefill_tps"] = short[0]["prefill_tps"]
        shas = {r["output_sha256"] for r in short}
        res["all_requests_agree"] = len(shas) == 1
        res["greedy_output_sha256"] = short[0]["output_sha256"]
        res["rtx3090_ref_sha256"] = cfg["ref_sha256"]
        res["greedy_parity_vs_rtx3090"] = short[0]["output_sha256"].startswith(cfg["ref_sha256"])
        if cfg["draft"]:
            res["acceptance_rate_pct"] = short[0]["acceptance_rate_pct"]
        if not args.skip_pp4096:
            if "tokens" not in tokens_cache:
                tokens_cache["tokens"] = build_pp4096(srv)
            pp = [srv.complete(tokens_cache["tokens"], 128) for _ in range(args.samples)]
            res["pp4096"] = pp
            res["pp4096_prefill_tps_median"] = statistics.median(r["prefill_tps"] for r in pp)
            res["pp4096_tg128_tps_median"] = statistics.median(r["decode_tps"] for r in pp)
        res["peak_rss_gib"] = srv.peak_rss_kib / 2**20
    res["state_after"] = power_state()
    res.update(log_signals(log))
    tg = (baseline or {}).get("tg128_tps")
    if tg and res["warm_decode_tps"]:
        res["warm_decode_vs_llama_bench_tg128"] = res["warm_decode_tps"] / tg
        # without a draft the server decodes the same graph llama-bench times, so it should land close to it
        res["throttle_suspect"] = not cfg["draft"] and res["warm_decode_tps"] < 0.8 * tg
    print(f"[bench] {name}: cold {res['cold_decode_tps']:.2f} tok/s, warm {res['warm_decode_tps'] or 0:.2f} tok/s, "
          f"parity {res['greedy_parity_vs_rtx3090']}", file=sys.stderr)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    md = Path(os.environ.get("CHONK_MODEL_DIR", Path.home() / "models/nemochonk-nano"))
    ap.add_argument("--model", type=Path, default=md / "NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf")
    ap.add_argument("--draft", type=Path, default=md / "mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf")
    ap.add_argument("--configs", default=",".join(CONFIGS), help="comma-separated subset of " + ", ".join(CONFIGS))
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--out", type=Path, default=REPO / "docs/receipts/m4max_metal_receipt.json")
    ap.add_argument("--logs", type=Path, default=REPO / "build/bench-logs")
    ap.add_argument("--skip-sha", action="store_true", help="do not hash the GGUFs (about a minute)")
    ap.add_argument("--skip-pp4096", action="store_true")
    ap.add_argument("--skip-llama-bench", action="store_true", help="do not record the llama-bench baseline")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, start nothing, write nothing")
    args = ap.parse_args()

    names = [c for c in args.configs.split(",") if c]
    unknown = [c for c in names if c not in CONFIGS]
    if unknown or not names:
        ap.error(f"unknown configs {unknown}; choose from {list(CONFIGS)}")
    if not 1 <= args.port <= 65535 or args.samples < 1:
        ap.error("--port must be 1-65535 and --samples >= 1")

    bin_dir = Path(os.environ.get("CHONK_BIN_DIR", REPO / "build/llama.cpp/build-metal/bin"))
    if args.dry_run:
        if not args.skip_llama_bench:
            print(f"llama-bench: {' '.join(redact(c) for c in llama_bench_cmd(bin_dir, args.model))}")
        for n in names:
            print(f"{n}: {' '.join(redact(c) for c in Server(n, CONFIGS[n], args.port, Path('-'), args.model, args.draft).cmd)}")
        print(f"receipt -> {redact(str(args.out))}")
        return 0

    for p in [args.model] + ([args.draft] if any(CONFIGS[n]["draft"] for n in names) else []):
        if not p.is_file():
            ap.error(f"missing {p}")
    args.logs.mkdir(parents=True, exist_ok=True)

    receipt = {
        "schema": "nemochonk-apple-silicon-metal-v1",
        "mode": "live",
        "created": datetime.now(timezone.utc).isoformat(),
        "host": host_info(bin_dir),
        "llama_cpp": {
            "base_commit": sh("git", "-C", str(bin_dir.parents[1]), "rev-parse", f"HEAD~{3}"),
            "head": sh("git", "-C", str(bin_dir.parents[1]), "rev-parse", "HEAD"),
            "patches": sh("git", "-C", str(bin_dir.parents[1]), "log", "--format=%s", "-3").splitlines(),
            "llama_server_sha256": sha256_file(bin_dir / "llama-server"),
        },
        "model": redact(str(args.model)),
        "draft": redact(str(args.draft)),
        "protocol": {
            "short_prompt": SHORT_PROMPT, "short_n_predict": 256, "seed": SEED, "temperature": 0,
            "samples": args.samples, "cold": "first request after load, --no-warmup",
            "pp4096": "4096 tokens of README.md + LICENSE, 128 generated", "endpoint": "/completion",
            "output_sha256": "sha256 of the response content (UTF-8)",
        },
        "rtx3090_reference": RTX3090,
        "runs": [],
    }
    if not args.skip_sha:
        print("[bench] hashing GGUFs", file=sys.stderr)
        receipt["model_sha256"] = sha256_file(args.model)
        receipt["model_sha256_matches_rtx3090"] = \
            receipt["model_sha256"] == "e79d2191f53f239f8e136d73a755d0cec24f28c12bf636005b4f5465d9cd474a"
        if args.draft.is_file():
            receipt["draft_sha256"] = sha256_file(args.draft)

    baseline = None
    if not args.skip_llama_bench:
        print("[bench] llama-bench pp512/tg128", file=sys.stderr)
        try:
            baseline = receipt["llama_bench"] = llama_bench(llama_bench_cmd(bin_dir, args.model))
        except (RuntimeError, subprocess.TimeoutExpired, json.JSONDecodeError, KeyError) as e:
            receipt["llama_bench"] = {"status": "failed", "error": redact(str(e))}

    tokens_cache: dict = {}
    for n in names:
        try:
            receipt["runs"].append(run_config(n, CONFIGS[n], args, args.logs, tokens_cache, baseline))
        except (RuntimeError, urllib.error.URLError) as e:
            receipt["runs"].append({"config": n, "status": "failed", "error": redact(str(e))})
            print(f"[bench] {n}: FAILED {e}", file=sys.stderr)
        # write after every config so a later crash keeps the earlier results
        if "tokens" in tokens_cache:
            receipt["protocol"]["pp4096_tokens_sha256"] = hashlib.sha256(
                json.dumps(tokens_cache["tokens"]).encode()).hexdigest()
        receipt["host"]["thermal_post"] = sh("pmset", "-g", "therm")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(receipt, indent=1) + "\n")
    print(f"[bench] receipt {redact(str(args.out))}", file=sys.stderr)
    return 1 if any(r.get("status") == "failed" for r in receipt["runs"]) else 0


if __name__ == "__main__":
    sys.exit(main())
