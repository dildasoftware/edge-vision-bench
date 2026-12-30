# Official CPU results (Sprint 5)

Measured on the target laptop (HP Victus, Intel Core i5-14500HX, Windows 11, on AC power,
Windows power plan "Balanced") on 29-30 Dec 2026 with `scripts/run_laptop_benchmark.ps1`.
The folders are kept exactly as `edgevision bench` wrote them.

- `20261229T220911Z_cpu-main/`: FP32 vs INT8, both heads, micro + offline + live, COCO val2017.
- `20261230T000734Z_cpu-threads/`: thread sweep (1, 2, 4, 6, 8, 12) for the end-to-end head.
- `../eval/`: FP32 accuracy gate (both within 1.0 point of the published values).

## Correction: VNNI

The manifests and reports say `VNNI: False`. That value is wrong: py-cpuinfo 9.0.0 checks only
AVX-512 VNNI (CPUID leaf 7, subleaf 0) and never reads AVX-VNNI (leaf 7, subleaf 1). Reading
`/proc/cpuinfo` on the same laptop (through its Linux VM) lists `avx_vnni` and no `avx512_vnni`,
so the target CPU **has AVX-VNNI**. The manifest collector was fixed after this run: it now
records `avx_vnni` and `avx512_vnni` separately and reports "unknown" instead of `False` where
AVX-VNNI cannot be read. The raw files are left unchanged.
