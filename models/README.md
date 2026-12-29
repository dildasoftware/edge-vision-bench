# models/

Model weights are not committed (AGPL-3.0 weights, large binaries). They are produced by
`scripts/export_onnx.py` in the tools environment (Sprint 2), and their SHA-256 hashes are
recorded in `models/manifest.json`, which is committed. The runtime refuses to load a model
whose hash does not match the manifest (REQ-SEC-002).
