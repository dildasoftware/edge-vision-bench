"""Summary, hypothesis flags, budget checks, figures and a Markdown report for one result folder.

Statistics (research report, Experiment B):

* per run: p50 / p90 / p95 / p99 of the samples;
* per variant: the median of the per-run values, plus the range of the run medians;
* speed-up = median(baseline) / median(variant) over the pooled samples, with a 95 % bootstrap
  interval (`telemetry.stats.bootstrap_ci`). If the interval contains 1.0 the report says that
  no significant difference was found. The pooled bootstrap treats samples as independent; the
  run-median range is printed next to it so run-to-run variance stays visible.

Hypotheses (docs/RESEARCH.md): H1 static INT8 is faster than FP32 on CPU, by an amount that
depends on VNNI; H2 per-channel INT8 loses at most 1.5 mAP50-95 points; H3 postprocess time grows
with the detection count on the NMS head and stays flatter on the NMS-free head.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from edgevision.bench.budgets import Budgets, evaluate, load_budgets
from edgevision.bench.load import OTHER_LOAD_LIMIT
from edgevision.bench.results import ResultStore
from edgevision.telemetry.stats import bootstrap_ci

# Categorical slots of the validated default palette (dataviz skill), used in this fixed order.
PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
PCT = (50, 90, 95, 99)
H2_MAX_DROP = 1.5

Json = dict[str, Any]


def _percentiles(samples: npt.NDArray[np.float64]) -> dict[str, float]:
    values = np.percentile(samples, PCT)
    return {f"p{p}_ms": round(float(v), 3) for p, v in zip(PCT, values, strict=True)}


def _load(store: ResultStore, pattern: str) -> list[Json]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in store.list(pattern)]


def _key(run: Json) -> str:
    return f"{run['variant']}@{run['threads']}t"


def _pool(runs: list[Json], field: str) -> npt.NDArray[np.float64]:
    return np.concatenate([np.asarray(r[field], dtype=np.float64) for r in runs])


def _load_summary(runs: list[Json]) -> Json:
    loads = [r["other_load"] for r in runs if r.get("other_load") is not None]
    if not loads:
        return {"other_load_max": None, "busy_runs": None}
    return {
        "other_load_max": round(max(loads), 4),
        "busy_runs": sum(1 for v in loads if v > OTHER_LOAD_LIMIT),
    }


def busy_runs(store: ResultStore) -> list[str]:
    """Run files measured while other programs kept the CPU busy (validity check)."""
    flagged = []
    for mode in ("micro", "offline", "live"):
        for path in store.list(f"runs/{mode}/*.json"):
            load = json.loads(path.read_text(encoding="utf-8")).get("other_load")
            if load is not None and load > OTHER_LOAD_LIMIT:
                flagged.append(f"{mode}/{path.name} ({load:.0%})")
    return flagged


def _micro_summary(runs: list[Json]) -> Json:
    per_run = [_percentiles(np.asarray(r["samples_ms"], dtype=np.float64)) for r in runs]
    medians = [p["p50_ms"] for p in per_run]
    return {
        **{k: round(float(np.median([p[k] for p in per_run])), 3) for k in per_run[0]},
        "runs": len(runs),
        "samples": int(sum(len(r["samples_ms"]) for r in runs)),
        "run_p50_min_ms": min(medians),
        "run_p50_max_ms": max(medians),
        "model": runs[0]["model"],
        "model_bytes": runs[0]["model_bytes"],
        "rss_after_open_mb": float(np.median([r["rss_after_open_mb"] for r in runs])),
        "provider": runs[0]["provider"],
        **_load_summary(runs),
    }


def _tail(samples: npt.NDArray[np.float64], prefix: str) -> Json:
    return {f"{prefix}_p{p}_ms": round(float(np.percentile(samples, p)), 3) for p in (50, 95, 99)}


def _offline_summary(runs: list[Json]) -> Json:
    stages = {
        s: np.concatenate([np.asarray(r["stages_ms"][s], dtype=np.float64) for r in runs])
        for s in runs[0]["stages_ms"]
    }
    detections = _pool(runs, "n_detections")
    post = stages.get("postprocess", np.zeros(0))
    slope = None
    if detections.size > 1 and np.ptp(detections) > 0:
        slope = round(float(np.polyfit(detections, post, 1)[0]), 5)
    frames = int(sum(r["frames"] for r in runs))
    wall = float(sum(r["wall_s"] for r in runs))
    return {
        "frames": frames,
        "throughput_fps": round(frames / wall, 2) if wall > 0 else None,
        **_tail(_pool(runs, "service_ms"), "service"),
        "stages_p50_ms": {s: round(float(np.median(v)), 3) for s, v in stages.items()},
        "stages_p99_ms": {s: round(float(np.percentile(v, 99)), 3) for s, v in stages.items()},
        "postprocess_slope_ms_per_detection": slope,
        "detections_mean": round(float(detections.mean()), 2),
        **_load_summary(runs),
    }


def _live_summary(runs: list[Json]) -> Json:
    frames = int(sum(r["frames"] for r in runs))
    dropped = int(sum(r["dropped"] for r in runs))
    return {
        "frames": frames,
        "dropped": dropped,
        "drop_rate": round(dropped / (frames + dropped), 4) if frames + dropped else None,
        **_tail(_pool(runs, "detect_e2e_ms"), "detect_e2e"),
        **_tail(_pool(runs, "service_ms"), "service"),
        "source": runs[0]["source"],
        **_load_summary(runs),
    }


def summarise(store: ResultStore) -> Json:
    manifest = store.manifest()
    plan = manifest.get("plan", {})
    baselines = {v["name"]: v.get("baseline") for v in plan.get("variants", [])}
    runs = {mode: _load(store, f"runs/{mode}/*.json") for mode in ("micro", "offline", "live")}
    summaries = {"micro": _micro_summary, "offline": _offline_summary, "live": _live_summary}

    variants: dict[str, Json] = {}
    for run in [r for mode_runs in runs.values() for r in mode_runs]:
        variants.setdefault(_key(run), {"variant": run["variant"], "threads": run["threads"]})
    pooled: dict[str, npt.NDArray[np.float64]] = {}
    for key, entry in variants.items():
        for mode, mode_runs in runs.items():
            mine = [r for r in mode_runs if _key(r) == key]
            if mine:
                entry[mode] = summaries[mode](mine)
        micro = [r for r in runs["micro"] if _key(r) == key]
        if micro:
            pooled[key] = _pool(micro, "samples_ms")

    speedups: Json = {}
    for key, entry in variants.items():
        base_name = baselines.get(entry["variant"])
        base_key = f"{base_name}@{entry['threads']}t"
        if base_name is None or key not in pooled or base_key not in pooled:
            continue
        ci = bootstrap_ci(pooled[base_key], pooled[key], n_resamples=1000, seed=0)
        speedups[key] = {
            "baseline": base_key,
            "speedup": round(ci.point, 3),
            "ci95": [round(ci.low, 3), round(ci.high, 3)],
            "significant": not ci.contains(1.0),
        }

    by_variant = {a["variant"]: a for a in _load(store, "accuracy/*.json")}
    accuracy: Json = {}
    for name, acc in by_variant.items():
        points = round(acc["stats"]["map50_95"] * 100, 2)
        base = baselines.get(name)
        drop = None
        if base is not None and base in by_variant:
            drop = round(by_variant[base]["stats"]["map50_95"] * 100 - points, 2)
        accuracy[name] = {
            "map50_95_points": points,
            "map50_points": round(acc["stats"]["map50"] * 100, 2),
            "images": acc["images"],
            "precision": acc["precision"],
            "head": acc.get("head"),
            "map_drop_points": drop,
        }
    return {
        "quick": bool(manifest.get("quick")),
        "cpu": manifest.get("cpu", {}),
        "variants": variants,
        "speedups": speedups,
        "accuracy": accuracy,
        "hypotheses": hypotheses(variants, speedups, accuracy, manifest),
        "busy_runs": busy_runs(store),
    }


def _no_data() -> Json:
    return {"status": "no data", "detail": {}}


def hypotheses(variants: Json, speedups: Json, accuracy: Json, manifest: Json) -> Json:
    models: Json = manifest.get("models", {})

    def info(variant: str) -> Json:
        value: Json = models.get(variant, {})
        return value

    static = {
        k: s for k, s in speedups.items() if info(variants[k]["variant"]).get("precision") == "int8"
    }
    h1 = _no_data()
    if static:
        faster = all(s["significant"] and s["speedup"] > 1 for s in static.values())
        h1 = {
            "status": "supported" if faster else "not supported",
            "detail": {
                k: f"x{s['speedup']} (95 % CI {s['ci95'][0]}-{s['ci95'][1]})"
                for k, s in static.items()
            },
            "vnni": manifest.get("cpu", {}).get("vnni"),
        }

    def counts_for_h2(name: str, acc: Json) -> bool:
        quant: Json = info(name).get("quantization", {})
        return (
            acc["map_drop_points"] is not None
            and quant.get("mode") == "static"
            and bool(quant.get("per_channel"))
            and int(quant.get("excluded_head_nodes", 0)) > 0  # the full-head ablation is not H2
        )

    per_channel = {n: a for n, a in accuracy.items() if counts_for_h2(n, a)}
    h2 = _no_data()
    if per_channel:
        within = all(a["map_drop_points"] <= H2_MAX_DROP for a in per_channel.values())
        h2 = {
            "status": "supported" if within else "refuted",
            "detail": {n: f"-{a['map_drop_points']} points" for n, a in per_channel.items()},
        }

    heads: dict[str, Json] = {}
    for entry in variants.values():
        model = info(entry["variant"])
        if model.get("precision") == "fp32" and "offline" in entry:
            heads[str(model.get("head"))] = entry["offline"]
    h3 = _no_data()
    if {"raw", "end2end"} <= heads.keys():
        raw, e2e = heads["raw"], heads["end2end"]
        slope_raw = raw["postprocess_slope_ms_per_detection"]
        slope_e2e = e2e["postprocess_slope_ms_per_detection"]
        flatter = slope_raw is not None and slope_e2e is not None and slope_e2e < slope_raw
        lower_tail = e2e["stages_p99_ms"]["postprocess"] < raw["stages_p99_ms"]["postprocess"]

        def describe(p: Json) -> str:
            slope = p["postprocess_slope_ms_per_detection"]
            tail = p["stages_p99_ms"]["postprocess"]
            return f"slope {slope} ms/detection, postprocess p99 {tail} ms"

        h3 = {
            "status": "supported" if flatter and lower_tail else "not supported",
            "detail": {"raw": describe(raw), "end2end": describe(e2e)},
        }
    return {"H1": h1, "H2": h2, "H3": h3}


# -- figures ----------------------------------------------------------------------------------


def _style(ax: Any) -> None:
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK_2)


def _save(fig: Any, store: ResultStore, name: str, made: list[str]) -> None:
    fig.tight_layout()
    fig.savefig(store.path(name), dpi=150)
    made.append(name)


def figures(store: ResultStore, summary: Json) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "text.color": INK})
    made: list[str] = []
    variants: Json = summary["variants"]
    keys = sorted(variants)[: len(PALETTE)]  # colour follows the variant name, never its rank
    colors = {k: PALETTE[i] for i, k in enumerate(keys)}

    micro_runs = _load(store, "runs/micro/*.json")
    if micro_runs:
        fig, ax = plt.subplots(figsize=(7.5, 4))
        for key in keys:
            runs = [r for r in micro_runs if _key(r) == key]
            if runs:
                samples = np.sort(_pool(runs, "samples_ms"))
                y = np.linspace(0, 1, samples.size)
                ax.plot(samples, y, lw=2, color=colors[key], label=key)
        ax.set_xlabel("session.run latency (ms)", color=INK_2)
        ax.set_ylabel("share of calls at or below", color=INK_2)
        ax.set_title("Model latency CDF (micro benchmark)", loc="left")
        _style(ax)
        ax.legend(frameon=False, fontsize=8)
        _save(fig, store, "figures/latency_cdf.png", made)
        plt.close(fig)

    with_pipeline = [k for k in keys if "offline" in variants[k]]
    if with_pipeline:
        # Offline queue wait is back-pressure, not latency, so it is left out of the bars.
        stages = [
            s for s in variants[with_pipeline[0]]["offline"]["stages_p50_ms"] if s != "queue_wait"
        ]
        fig, ax = plt.subplots(figsize=(7.5, 0.6 * len(with_pipeline) + 1.8))
        for row, key in enumerate(with_pipeline):
            left = 0.0
            for i, stage in enumerate(stages):
                value = variants[key]["offline"]["stages_p50_ms"][stage]
                ax.barh(
                    row,
                    value,
                    left=left,
                    color=PALETTE[i % len(PALETTE)],
                    edgecolor="white",
                    linewidth=2,
                    height=0.6,
                    label=stage if row == 0 else None,
                )
                left += value
        ax.set_yticks(range(len(with_pipeline)), with_pipeline)
        ax.set_xlabel("median stage time (ms), offline pipeline, queue wait left out", color=INK_2)
        ax.set_title("Where the time goes", loc="left")
        _style(ax)
        ax.legend(
            frameon=False, fontsize=8, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.3)
        )
        _save(fig, store, "figures/stage_breakdown.png", made)
        plt.close(fig)

    points = []
    for key in keys:
        name = variants[key]["variant"]
        if "micro" in variants[key] and name in summary["accuracy"]:
            map_points = summary["accuracy"][name]["map50_95_points"]
            points.append((key, variants[key]["micro"]["p90_ms"], map_points))
    if points:
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for key, x, y in points:  # one hue; the direct label carries identity
            ax.scatter(x, y, s=64, color=PALETTE[0], edgecolor="white", linewidth=2, zorder=3)
            ax.annotate(
                key, (x, y), xytext=(6, 4), textcoords="offset points", color=INK, fontsize=8
            )
        ax.set_xlabel("model p90 latency (ms), lower is better", color=INK_2)
        ax.set_ylabel("COCO mAP50-95 (points)", color=INK_2)
        ax.set_title("Accuracy vs latency", loc="left")
        _style(ax)
        _save(fig, store, "figures/pareto.png", made)
        plt.close(fig)

    models: Json = store.manifest().get("models", {})
    fp32: dict[str, list[Json]] = {}
    for run in _load(store, "runs/offline/*.json"):
        model = models.get(run["variant"], {})
        if model.get("precision") == "fp32":
            fp32.setdefault(str(model.get("head")), []).append(run)
    if fp32:
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for i, (head, runs) in enumerate(sorted(fp32.items())):
            post = np.concatenate([np.asarray(r["stages_ms"]["postprocess"]) for r in runs])
            ax.scatter(
                _pool(runs, "n_detections"),
                post,
                s=12,
                alpha=0.6,
                color=PALETTE[i],
                label=f"{head} head (FP32)",
            )
        ax.set_xlabel("detections in the frame", color=INK_2)
        ax.set_ylabel("postprocess time (ms)", color=INK_2)
        ax.set_title("H3: postprocess cost vs detections", loc="left")
        _style(ax)
        ax.legend(frameon=False, fontsize=8)
        _save(fig, store, "figures/h3_postprocess.png", made)
        plt.close(fig)
    return made


# -- markdown ---------------------------------------------------------------------------------


def _fmt(value: Any) -> str:
    return "-" if value is None else str(value)


def _row(*cells: Any) -> str:
    return "| " + " | ".join(_fmt(c) for c in cells) + " |"


def _header(*names: str) -> list[str]:
    return [_row(*names), _row(*["---"] * len(names))]


def _environment(manifest: Json) -> list[str]:
    cpu, plan = manifest.get("cpu", {}), manifest.get("plan", {})
    git, power = manifest.get("git", {}), manifest.get("power", {})
    cores = f"{cpu.get('physical_cores')} physical / {cpu.get('logical_cores')} logical cores"
    runtime = f"ONNX Runtime {manifest['onnxruntime']['version']}"
    return [
        "## Environment",
        "",
        f"- CPU: {_fmt(cpu.get('brand'))} ({cores}); AVX-VNNI: {_fmt(cpu.get('avx_vnni'))};"
        f" AVX-512 VNNI: {_fmt(cpu.get('avx512_vnni'))}; AVX-512: {_fmt(cpu.get('avx512'))}"
        " (- = not detectable on this OS)",
        f"- OS: {manifest['os']['system']} {manifest['os']['release']};"
        f" Python {manifest['python']['version']}; {runtime}",
        f"- Git: {_fmt(git.get('commit'))} (dirty: {_fmt(git.get('dirty'))});"
        f" on AC power: {_fmt(power.get('on_ac'))}",
        f"- Protocol: {plan.get('runs_per_variant')} runs per variant; a run lasts"
        f" >= {plan.get('min_samples')} samples and >= {plan.get('min_seconds')} s;"
        f" {plan.get('warmup_calls')} warm-up calls; {plan.get('cooldown_s')} s cool-down;"
        " ABAB order (manifest.json `schedule`)",
    ]


def _latency_tables(summary: Json) -> list[str]:
    variants: Json = summary["variants"]
    lines = ["## Model latency (micro benchmark, session.run only)", ""]
    lines += _header("Variant", "p50 ms", "p90 ms", "p95 ms", "p99 ms", "run p50 range", "samples")
    for key, v in sorted(variants.items()):
        m = v.get("micro")
        if m:
            spread = f"{m['run_p50_min_ms']}-{m['run_p50_max_ms']}"
            values = (m["p50_ms"], m["p90_ms"], m["p95_ms"], m["p99_ms"], spread, m["samples"])
            lines.append(_row(key, *values))
    if summary["speedups"]:
        lines += ["", *_header("Variant", "vs", "speed-up", "95 % CI", "significant")]
        for key, s in sorted(summary["speedups"].items()):
            verdict = "yes" if s["significant"] else "no significant difference"
            ci = f"{s['ci95'][0]}-{s['ci95'][1]}"
            lines.append(_row(key, s["baseline"], f"x{s['speedup']}", ci, verdict))

    offline = {k: v["offline"] for k, v in variants.items() if "offline" in v}
    if offline:
        lines += ["", "## Offline pipeline (every frame processed; service = dequeue to done)", ""]
        lines += _header(
            "Variant", "frames", "throughput FPS", "service p50", "service p95", "service p99",
            "inference p50", "postprocess p50 / p99", "mean detections",
        )  # fmt: skip
        for key, p in sorted(offline.items()):
            st, st99 = p["stages_p50_ms"], p["stages_p99_ms"]
            post = f"{st.get('postprocess')} / {st99.get('postprocess')}"
            cells = (
                p["frames"], p["throughput_fps"], p["service_p50_ms"], p["service_p95_ms"],
                p["service_p99_ms"], st.get("inference"), post, p["detections_mean"],
            )  # fmt: skip
            lines.append(_row(key, *cells))

    live = {k: v["live"] for k, v in variants.items() if "live" in v}
    if live:
        lines += ["", "## Live pipeline (paced source, stale frames dropped)", ""]
        lines += _header(
            "Variant", "frames", "drop rate", "e2e p50", "e2e p95", "e2e p99", "service p95"
        )
        for key, p in sorted(live.items()):
            live_cells = (
                p["frames"], p["drop_rate"], p["detect_e2e_p50_ms"], p["detect_e2e_p95_ms"],
                p["detect_e2e_p99_ms"], p["service_p95_ms"],
            )  # fmt: skip
            lines.append(_row(key, *live_cells))
    return lines


def markdown(summary: Json, checks: list[Json], manifest: Json, figs: list[str]) -> str:
    lines = [f"# Benchmark report: {manifest.get('plan', {}).get('name', '?')}", ""]
    if summary["quick"]:
        lines += ["> **QUICK DRY RUN.** Shortened limits; these numbers are not a benchmark.", ""]
    busy = summary.get("busy_runs") or []
    if busy:
        lines += [
            f"> **INVALID LATENCY: {len(busy)} run(s) measured while other programs used more than"
            f" {OTHER_LOAD_LIMIT:.0%} of the CPU.** Accuracy is unaffected; re-run the timing on an"
            " idle machine. Runs: " + ", ".join(busy[:12]) + (" ..." if len(busy) > 12 else ""),
            "",
        ]
    lines += [*_environment(manifest), "", *_latency_tables(summary)]

    if summary["accuracy"]:
        lines += ["", "## Accuracy (pycocotools)", ""]
        lines += _header("Variant", "images", "mAP50-95", "mAP50", "drop vs FP32")
        for name, a in sorted(summary["accuracy"].items()):
            cells = (a["images"], a["map50_95_points"], a["map50_points"], a["map_drop_points"])
            lines.append(_row(name, *cells))

    lines += ["", "## Hypotheses", ""]
    for name, h in summary["hypotheses"].items():
        vnni = f" (VNNI: {h['vnni']})" if "vnni" in h else ""
        lines.append(f"- **{name}: {h['status']}**{vnni}")
        lines += [f"  - {k}: {d}" for k, d in h["detail"].items()]

    lines += ["", "## Budget checks", "", *_header("Check", "status", "value", "limit")]
    lines += [_row(c["name"], c["status"], c["value"], c["limit"]) for c in checks]
    if figs:
        lines += ["", "## Figures", "", *[f"![{Path(f).stem}]({f})" for f in figs]]
    return "\n".join(lines) + "\n"


def build_report(folder: Path, budgets_path: Path | None = None) -> Path:
    store = ResultStore(folder)
    manifest = store.manifest()
    summary = summarise(store)
    budgets = load_budgets(budgets_path) if budgets_path is not None else Budgets()
    checks = [c.to_dict() for c in evaluate(summary, budgets)]
    figs = figures(store, summary)
    store.write_json("summary.json", {**summary, "budget_checks": checks})
    report = store.path("report.md")
    report.write_text(markdown(summary, checks, manifest, figs), encoding="utf-8")
    return report
