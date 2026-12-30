#!/usr/bin/env python3
"""Compare candidate and baseline Basalt builds with basalt-bench to catch release regressions.

Runs basalt-bench in ABBA (A1, B1, B2, A2) or AB order against two engine binaries, or compares saved
`basalt-bench -o json` outputs, flags throughput and draft-acceptance drops, and prints a Markdown
table ready for GitHub release notes.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class MetricComparison:
    test: str
    is_decode: bool
    base_runs: tuple[float, ...]
    cand_runs: tuple[float, ...]
    base_mean: float
    cand_mean: float
    delta_pct: float
    base_accept: float | None
    cand_accept: float | None
    accept_delta_pp: float | None
    speed_regressed: bool
    accept_regressed: bool


def default_bench_bin() -> Path:
    """Locate the built basalt-bench executable beside this repository."""
    suffix = ".exe" if os.name == "nt" else ""
    return ROOT / "bin" / f"basalt-bench{suffix}"


def _extract_summary(doc: dict) -> dict[str, dict]:
    """Index per-test mean throughput and acceptance from a basalt-bench JSON document."""
    out: dict[str, dict] = {}
    for row in doc.get("summary") or []:
        name = str(row["test"])
        tok_s = float(row["tok_s_mean"])
        accept = row.get("accept_pct_mean")
        out[name] = {
            "tok_s": tok_s,
            "is_decode": accept is not None or name.startswith("tg "),
            "accept_pct": float(accept) if accept is not None else None,
        }
    return out


def _meta_label(doc: dict, fallback: str) -> str:
    """Return a concise human-readable build label for a benchmark run."""
    ver = str(doc.get("engine_version") or "").strip()
    commit = str(doc.get("commit") or "").strip()
    if ver and commit and commit not in ver:
        return f"{ver} (`{commit}`)"
    return ver or commit or fallback


def _gpu_names(doc: dict) -> list[str]:
    """Extract GPU names recorded at benchmark startup."""
    return [str(g.get("name", "")) for g in (doc.get("gpus") or []) if g.get("name")]


def _normalize_engine_args(args_str: str) -> str:
    """Strip per-invocation temporary --draft-log paths so identical configs compare equal."""
    parts = args_str.split()
    out: list[str] = []
    i = 0
    while i < len(parts):
        if parts[i] == "--draft-log" and i + 1 < len(parts):
            i += 2
            continue
        out.append(parts[i])
        i += 1
    return " ".join(out)


def check_metadata(base_docs: list[dict], cand_docs: list[dict]) -> list[str]:
    """Flag environment or configuration mismatches that invalidate a performance comparison."""
    warnings: list[str] = []
    if not base_docs or not cand_docs:
        return warnings
    ref = base_docs[0]
    ref_gpus = _gpu_names(ref)
    ref_power = ref.get("power_limit")
    ref_model = Path(str(ref.get("model") or "")).name
    ref_args = _normalize_engine_args(str(ref.get("engine_args") or ""))
    for tag, doc in [("baseline", d) for d in base_docs[1:]] + [("candidate", d) for d in cand_docs]:
        if _gpu_names(doc) != ref_gpus:
            warnings.append(f"{tag} GPU mismatch: {_gpu_names(doc)} vs {ref_gpus}")
        if doc.get("power_limit") != ref_power:
            warnings.append(f"{tag} power limit mismatch: {doc.get('power_limit')} vs {ref_power}")
        model_name = Path(str(doc.get("model") or "")).name
        if model_name != ref_model:
            warnings.append(f"{tag} model mismatch: {model_name} vs {ref_model}")
        if _normalize_engine_args(str(doc.get("engine_args") or "")) != ref_args:
            warnings.append(f"{tag} engine_args differ from baseline")
        if doc.get("lossy"):
            warnings.append(f"{tag} ran with lossy flags: {', '.join(doc['lossy'])}")
    if ref.get("lossy"):
        warnings.append(f"baseline ran with lossy flags: {', '.join(ref['lossy'])}")
    return warnings


def compare_docs(
    base_docs: list[dict],
    cand_docs: list[dict],
    *,
    max_drop_pct: float = 3.0,
    max_accept_drop_pp: float = 2.0,
) -> list[MetricComparison]:
    """Aggregate baseline and candidate runs per test and flag regressions beyond thresholds."""
    base_maps = [_extract_summary(d) for d in base_docs]
    cand_maps = [_extract_summary(d) for d in cand_docs]
    ordered_tests: list[str] = []
    for m in base_maps + cand_maps:
        for test in m:
            if test not in ordered_tests:
                ordered_tests.append(test)

    rows: list[MetricComparison] = []
    for test in ordered_tests:
        b_vals = [m[test]["tok_s"] for m in base_maps if test in m]
        c_vals = [m[test]["tok_s"] for m in cand_maps if test in m]
        if not b_vals or not c_vals:
            continue
        is_decode = any(m[test]["is_decode"] for m in base_maps + cand_maps if test in m)
        b_mean = statistics.fmean(b_vals)
        c_mean = statistics.fmean(c_vals)
        delta_pct = ((c_mean - b_mean) / b_mean * 100.0) if b_mean > 0 else math.nan
        b_acc_vals = [m[test]["accept_pct"] for m in base_maps if test in m and m[test]["accept_pct"] is not None]
        c_acc_vals = [m[test]["accept_pct"] for m in cand_maps if test in m and m[test]["accept_pct"] is not None]
        b_acc = statistics.fmean(b_acc_vals) if b_acc_vals else None
        c_acc = statistics.fmean(c_acc_vals) if c_acc_vals else None
        acc_delta = (c_acc - b_acc) if (b_acc is not None and c_acc is not None) else None
        speed_regressed = not math.isfinite(delta_pct) or delta_pct < -abs(max_drop_pct)
        accept_regressed = acc_delta is not None and acc_delta < -abs(max_accept_drop_pp)
        rows.append(MetricComparison(
            test=test,
            is_decode=is_decode,
            base_runs=tuple(b_vals),
            cand_runs=tuple(c_vals),
            base_mean=b_mean,
            cand_mean=c_mean,
            delta_pct=delta_pct,
            base_accept=b_acc,
            cand_accept=c_acc,
            accept_delta_pp=acc_delta,
            speed_regressed=speed_regressed,
            accept_regressed=accept_regressed,
        ))
    return rows


def render_markdown(
    base_docs: list[dict],
    cand_docs: list[dict],
    rows: list[MetricComparison],
    warnings: list[str],
    *,
    base_label: str = "",
    cand_label: str = "",
    run_order: str = "",
    max_drop_pct: float = 3.0,
    max_accept_drop_pp: float = 2.0,
) -> str:
    """Format benchmark comparison results as a Markdown section for release notes."""
    ref = cand_docs[0] if cand_docs else base_docs[0]
    b_name = base_label or _meta_label(base_docs[0], "baseline")
    c_name = cand_label or _meta_label(cand_docs[0], "candidate")
    gpus = ", ".join(_gpu_names(ref)) or "unknown GPU"
    power = ref.get("power_limit") or "unknown"
    model = Path(str(ref.get("model") or "unknown")).name
    engine_args = _normalize_engine_args(str(ref.get("engine_args") or ""))

    lines = [
        f"### Benchmark ({b_name} vs {c_name})",
        f"- **Hardware:** {gpus} (power limit {power}, driver {ref.get('driver') or 'unknown'})",
        f"- **Model:** `{model}`",
    ]
    if run_order:
        lines.append(f"- **Run order:** {run_order}")
    if engine_args:
        lines.append(f"- **Engine args:** `{engine_args}`")
    lines.append("")
    lines.append("| Test | Baseline (t/s) | Candidate (t/s) | Delta | Accept % (Base -> Cand) | Status |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for r in rows:
        delta_s = f"{r.delta_pct:+.1f}%" if math.isfinite(r.delta_pct) else "n/a"
        if r.base_accept is not None and r.cand_accept is not None:
            acc_s = f"{r.base_accept:.1f}% -> {r.cand_accept:.1f}% ({r.accept_delta_pp:+.1f} pp)"
        else:
            acc_s = "-"
        flags = []
        if r.speed_regressed:
            flags.append(f"REGRESSION (>{max_drop_pct:.1f}% drop)")
        if r.accept_regressed:
            flags.append(f"ACCEPT DROP (>{max_accept_drop_pp:.1f} pp)")
        status = ", ".join(flags) if flags else "OK"
        lines.append(f"| `{r.test}` | {r.base_mean:.1f} | {r.cand_mean:.1f} | {delta_s} | {acc_s} | {status} |")

    if any(len(r.base_runs) > 1 or len(r.cand_runs) > 1 for r in rows):
        lines.append("")
        lines.append("Per-run measurements (t/s):")
        for r in rows:
            b_list = ", ".join(f"{v:.1f}" for v in r.base_runs)
            c_list = ", ".join(f"{v:.1f}" for v in r.cand_runs)
            lines.append(f"- `{r.test}`: baseline `[{b_list}]`, candidate `[{c_list}]`")

    if warnings:
        lines.append("")
        lines.append("Warnings:")
        for w in warnings:
            lines.append(f"- {w}")

    return "\n".join(lines) + "\n"


def run_single(
    bench_bin: Path,
    engine_bin: Path,
    model: str,
    *,
    prompts: str,
    tasks: str,
    reps: int,
    seed: int,
    engine_args: list[str],
    out_path: Path,
) -> dict:
    """Execute one basalt-bench JSON run against `engine_bin` and save its raw JSON."""
    cmd = [
        str(bench_bin),
        "--engine", str(engine_bin),
        "--model", model,
        "-o", "json",
        "-r", str(reps),
        "--seed", str(seed),
    ]
    if prompts:
        cmd += ["-p", prompts]
    if tasks:
        cmd += ["-t", tasks]
    if engine_args:
        cmd += ["--", *engine_args]

    print(f"[release_bench] running: {' '.join(cmd)}", file=sys.stderr, flush=True)
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=None, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"basalt-bench failed with exit code {proc.returncode} for {engine_bin}")
    raw = proc.stdout.strip()
    start = raw.find("{")
    if start < 0:
        raise RuntimeError(f"basalt-bench produced no JSON output for {engine_bin}")
    doc = json.loads(raw[start:])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


def _parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Run basalt-bench on baseline and candidate engines, then compare.")
    run_p.add_argument("--baseline-engine", required=True, type=Path, help="Path to previous release basalt binary.")
    run_p.add_argument("--candidate-engine", required=True, type=Path, help="Path to candidate release basalt binary.")
    run_p.add_argument("--model", required=True, help="Path to .basalt model file.")
    run_p.add_argument("--bench-bin", type=Path, default=default_bench_bin(), help="Path to basalt-bench binary.")
    run_p.add_argument("--prompts", default="8192,16384", help="Prefill depths (comma list, empty to skip).")
    run_p.add_argument("--tasks", default="conv,struct,prose", help="Decode fixtures (comma list, empty to skip).")
    run_p.add_argument("--reps", type=int, default=1, help="Repetitions per basalt-bench invocation.")
    run_p.add_argument("--seed", type=int, default=1, help="Deterministic sampling seed.")
    run_p.add_argument("--no-abba", action="store_true", help="Run single A, B pair instead of A1, B1, B2, A2.")
    run_p.add_argument("--baseline-label", default="", help="Display label for baseline in the Markdown table.")
    run_p.add_argument("--candidate-label", default="", help="Display label for candidate in the Markdown table.")
    run_p.add_argument("--max-drop-pct", type=float, default=3.0, help="Fail if throughput drops more than this %%.")
    run_p.add_argument("--max-accept-drop-pp", type=float, default=2.0, help="Fail if accept %% drops more than this.")
    run_p.add_argument("--out-dir", type=Path, default=Path("build-local/release-bench"), help="Directory for JSON/MD.")
    run_p.add_argument("engine_args", nargs=argparse.REMAINDER, help="Extra engine args after --.")

    cmp_p = sub.add_parser("compare", help="Compare saved basalt-bench -o json files.")
    cmp_p.add_argument("--baseline", nargs="+", required=True, type=Path, help="Baseline JSON file(s).")
    cmp_p.add_argument("--candidate", nargs="+", required=True, type=Path, help="Candidate JSON file(s).")
    cmp_p.add_argument("--baseline-label", default="", help="Display label for baseline in the Markdown table.")
    cmp_p.add_argument("--candidate-label", default="", help="Display label for candidate in the Markdown table.")
    cmp_p.add_argument("--run-order", default="", help="Optional run order note (e.g. A1, B1, B2, A2).")
    cmp_p.add_argument("--max-drop-pct", type=float, default=3.0, help="Fail if throughput drops more than this %%.")
    cmp_p.add_argument("--max-accept-drop-pp", type=float, default=2.0, help="Fail if accept %% drops more than this.")
    cmp_p.add_argument("--out", type=Path, default=None, help="Optional path to write Markdown report.")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    if args.cmd == "run":
        extra = list(args.engine_args)
        if extra and extra[0] == "--":
            extra = extra[1:]
        schedule = [("A1", "base", args.baseline_engine), ("B1", "cand", args.candidate_engine)]
        if not args.no_abba:
            schedule += [("B2", "cand", args.candidate_engine), ("A2", "base", args.baseline_engine)]
        base_docs: list[dict] = []
        cand_docs: list[dict] = []
        for slot, role, engine in schedule:
            doc = run_single(
                args.bench_bin,
                engine,
                args.model,
                prompts=args.prompts,
                tasks=args.tasks,
                reps=args.reps,
                seed=args.seed,
                engine_args=extra,
                out_path=args.out_dir / f"{slot}.json",
            )
            (base_docs if role == "base" else cand_docs).append(doc)
        run_order = ", ".join(slot for slot, _, _ in schedule)
        out_md = args.out_dir / "comparison.md"
    else:
        base_docs = [json.loads(p.read_text(encoding="utf-8")) for p in args.baseline]
        cand_docs = [json.loads(p.read_text(encoding="utf-8")) for p in args.candidate]
        run_order = args.run_order
        out_md = args.out

    rows = compare_docs(
        base_docs,
        cand_docs,
        max_drop_pct=args.max_drop_pct,
        max_accept_drop_pp=args.max_accept_drop_pp,
    )
    if not rows:
        print("release_bench: no overlapping tests found between baseline and candidate", file=sys.stderr)
        return 2
    warnings = check_metadata(base_docs, cand_docs)
    md = render_markdown(
        base_docs,
        cand_docs,
        rows,
        warnings,
        base_label=args.baseline_label,
        cand_label=args.candidate_label,
        run_order=run_order,
        max_drop_pct=args.max_drop_pct,
        max_accept_drop_pp=args.max_accept_drop_pp,
    )
    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
    sys.stdout.write(md)
    failed = any(r.speed_regressed or r.accept_regressed for r in rows)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
