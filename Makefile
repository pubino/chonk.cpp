# chonk.cpp validation and Apple Silicon targets. CI runs `make check`.
.PHONY: help check lint test-scripts check-patches metal-build metal-test run smoke bench

help:
	@echo "check          lint + script tests + patch stack check (CI)"
	@echo "metal-build    fetch pinned llama.cpp, apply 05/06/08, build Metal binaries (macOS)"
	@echo "metal-test     test-backend-ops parity on MTL0 for the NemoChonk ops (macOS)"
	@echo "run            start llama-server with the Metal launcher (macOS, needs weights)"
	@echo "smoke          one cold + warm request with timings (macOS, needs weights)"
	@echo "bench          padded / compact / compact+MTP-2 vs the 3090 receipts -> docs/receipts (macOS, needs weights)"

check: lint test-scripts check-patches

lint:
	@for f in scripts/macos/*.zsh tests/*.zsh; do zsh -n "$$f" || exit 1; done; echo "zsh -n: ok"
	@python3 -I -c "import ast, sys; ast.parse(open(sys.argv[1]).read())" scripts/macos/bench_nemochonk_metal.py && echo "python parse: ok"

test-scripts:
	zsh tests/test_macos_scripts.zsh

check-patches:
	zsh tests/check_patch_stack.zsh

metal-build:
	scripts/macos/build_llamacpp_metal.zsh

metal-test:
	scripts/macos/test_metal_ops.zsh

run:
	scripts/macos/run_nemochonk_metal.zsh

smoke:
	scripts/macos/run_nemochonk_metal.zsh --smoke

bench:
	scripts/macos/bench_nemochonk_metal.py
