# models/

Model weights are not committed (AGPL-3.0 weights, large binaries). They are produced by
`scripts/export_onnx.py` in the tools environment (Sprint 2), and their SHA-256 hashes are
recorded in `models/manifest.json`, which is committed. The runtime refuses to load a model
whose hash does not match the manifest (REQ-SEC-002).

## Producing the models

```bash
uv venv .venvs/tools --python 3.12
uv pip install --python .venvs/tools/bin/python -r scripts/requirements-tools.txt
.venvs/tools/bin/python scripts/export_onnx.py --imgsz 640   # writes the .onnx files + manifest
.venvs/tools/bin/python scripts/make_golden.py               # refreshes tests/fixtures/golden/
uv run edgevision verify-model models/yolo26n_raw_640.onnx
```

On Windows use `.venvs\tools\Scripts\python.exe`. If your export produces different hashes
(another OS or toolchain), commit neither file blindly: rerun `make_golden.py`, run
`uv run pytest -m model`, and only then update `manifest.json` and the golden file together.

| File | Head | Output |
| --- | --- | --- |
| `yolo26n_raw_640.onnx` | one-to-many, needs NMS | (1, 84, 8400) |
| `yolo26n_end2end_640.onnx` | NMS-free | (1, 1000, 6) |
