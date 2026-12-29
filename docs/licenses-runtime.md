# Runtime dependency licenses

Generated from the runtime environment (`uv sync --frozen --no-dev --extra cpu`, Python 3.12) with
`pip-licenses --from=mixed --format=json --with-urls`. Long license texts are shortened to their
first line; see each project's URL for the full text. To regenerate, create the runtime-only
environment in a clean copy of the repo and point `pip-licenses --python` at its interpreter.
`fastapi` 0.170 pulls in `opentelemetry-api` (API package only; nothing is exported unless configured).

| Package | Version | License | URL |
| --- | --- | --- | --- |
| PyYAML | 6.0.5 | MIT; MIT License | https://pyyaml.org/ |
| annotated-doc | 0.0.7 | MIT | https://github.com/fastapi/annotated-doc |
| annotated-types | 0.9.0 | MIT | https://github.com/annotated-types/annotated-types |
| anyio | 4.16.0 | MIT | https://anyio.readthedocs.io/en/stable/versionhistory.html |
| click | 8.5.1 | BSD-3-Clause | https://github.com/pallets/click/ |
| edge-vision-bench | 0.1.0 | AGPL-3.0-only | UNKNOWN |
| fastapi | 0.170.1 | MIT | https://github.com/fastapi/fastapi |
| flatbuffers | 26.12.11 | Apache 2.0 | https://google.github.io/flatbuffers/ |
| h11 | 0.16.0 | MIT; MIT License | https://github.com/python-hyper/h11 |
| idna | 3.22 | BSD-3-Clause | https://github.com/kjd/idna |
| numpy | 2.6.0 | BSD-3-Clause AND 0BSD AND MIT AND CC0-1.0 | https://numpy.org |
| onnxruntime | 1.32.0 | MIT License | https://onnxruntime.ai |
| opencv-python-headless | 5.1.0.95 | Apache 2.0; Apache Software License | https://github.com/opencv/opencv-python |
| opentelemetry-api | 1.46.2 | Apache-2.0 | https://github.com/open-telemetry/opentelemetry-python/tree/main/opentelemetry-api |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause | https://github.com/pypa/packaging |
| protobuf | 7.37.1 | BSD-3-Clause | https://developers.google.com/protocol-buffers/ |
| psutil | 7.2.2 | BSD-3-Clause | https://github.com/giampaolo/psutil |
| pydantic | 2.14.4 | MIT | https://github.com/pydantic/pydantic |
| pydantic_core | 2.50.5 | MIT | https://github.com/pydantic |
| scipy | 1.18.1 | BSD License; Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy De... | https://scipy.org/ |
| starlette | 1.11.2 | BSD-3-Clause | https://github.com/Kludex/starlette |
| typing-inspection | 0.4.5 | MIT | https://github.com/pydantic/typing-inspection |
| typing_extensions | 4.16.0 | PSF-2.0 | https://github.com/python/typing_extensions |
| uvicorn | 0.58.0 | BSD-3-Clause | https://uvicorn.dev/ |
