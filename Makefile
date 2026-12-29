# Convenience targets for Linux, WSL and CI. On Windows run the commands directly
# (plan §3: every command is also written as a plain `uv run ...` invocation).

PYTEST_CI_MARKERS = not model and not gpu and not slow and not docker and not rtsp

.PHONY: sync lint format typecheck test test-all cov docker-cpu docker-offline-check licenses compose-smoke h4 bench-smoke bench

sync:
	uv sync --extra cpu

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run mypy

test:
	uv run pytest -m "$(PYTEST_CI_MARKERS)"

test-all:
	uv run pytest

cov:
	uv run pytest -m "$(PYTEST_CI_MARKERS)" --cov=edgevision --cov-report=term-missing

docker-cpu:
	docker build -f docker/Dockerfile.cpu -t edgevision:cpu .

docker-offline-check: docker-cpu
	docker run --rm --network none edgevision:cpu version

licenses:
	uv run pip-licenses --format=markdown --with-urls --order=license

compose-smoke:
	bash scripts/compose_smoke.sh

h4:
	uv run python scripts/h4_queue_experiment.py --duration 20 --out results/h4

bench-smoke:
	uv run edgevision bench --plan configs/bench_smoke_coco128.yaml --quick

bench:
	uv run edgevision bench --plan configs/bench_cpu.yaml
