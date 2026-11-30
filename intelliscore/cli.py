"""Command line: python -m intelliscore.cli {generate,train,score,monitor,serve}"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _read_jsonl(path: str):
    import gzip

    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="intelliscore")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="generate a synthetic dataset")
    g.add_argument("--n", type=int, default=20000)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--out", default=str(ROOT / "data" / "synthetic"))

    t = sub.add_parser("train", help="features, splits, Mode A + Mode B, validation report")
    t.add_argument("--data", default=str(ROOT / "data" / "synthetic"))
    t.add_argument("--artifacts", default=str(ROOT / "artifacts"))
    t.add_argument("--reports", default=str(ROOT / "reports"))
    t.add_argument("--learn-bounds", action="store_true", help="learn p05/p95 normalisation bounds from training data")
    t.add_argument("--seed", type=int, default=42)

    s = sub.add_parser("score", help="score one evidence JSON file")
    s.add_argument("evidence")
    s.add_argument("--mode", default="A", choices=["A", "B", "a", "b"])
    s.add_argument("--artifacts", default=str(ROOT / "artifacts"))
    s.add_argument("--full", action="store_true", help="print the full explanation (all factors)")

    mo = sub.add_parser("monitor", help="drift (PSI/KS) of a batch of applications vs the training reference")
    mo.add_argument("evidence", help=".jsonl or .jsonl.gz, one evidence JSON per line")
    mo.add_argument("--mode", default="A", choices=["A", "B", "a", "b"])
    mo.add_argument("--artifacts", default=str(ROOT / "artifacts"))
    mo.add_argument("--top", type=int, default=12, help="rows of the drift table to print")

    v = sub.add_parser("serve", help="run the versioned HTTP API")
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8000)

    args = ap.parse_args(argv)
    if args.cmd == "generate":
        from .synthetic import write_dataset

        print(json.dumps(write_dataset(args.out, args.n, args.seed), indent=2))
    elif args.cmd == "train":
        from .pipeline import run_pipeline

        res = run_pipeline(args.data, args.artifacts, args.reports, learn_bounds=args.learn_bounds, seed=args.seed)
        h = res["splits"]["holdout"]
        print(f"\nholdout AUC  Mode A {h['mode_a']['roc_auc']:.4f} | Mode B {h['mode_b']['roc_auc']:.4f}")
        print(f"holdout ECE  Mode A {h['mode_a']['calibration']['ece']:.4f} | Mode B {h['mode_b']['calibration']['ece']:.4f}")
        print(f"holdout Brier Mode A {h['mode_a']['calibration']['brier']:.4f} | Mode B {h['mode_b']['calibration']['brier']:.4f}")
        lat = res["latency_seconds"]
        print(f"scoring latency p95  Mode A {lat['A']['p95']:.3f}s | Mode B {lat['B']['p95']:.3f}s (limit {lat['limit']}s)")
        print(f"governance: {res['governance']['verdict']}")
        print(f"report: {Path(args.reports) / 'evaluation_report.md'}")
    elif args.cmd == "score":
        from .engine import IntelliScoreEngine

        engine = IntelliScoreEngine.from_artifacts(args.artifacts)
        result = engine.assess(json.loads(Path(args.evidence).read_text()), mode=args.mode)
        if not args.full:
            result["explanation"].pop("factors")
            result.pop("feature_formulas_raw")
        print(json.dumps(result, indent=2))
    elif args.cmd == "monitor":
        from .engine import IntelliScoreEngine
        from .monitoring import assessment_columns, drift_report, load_reference
        ref_path = Path(args.artifacts) / "drift_reference.json"
        if not ref_path.exists():
            print(f"no drift reference at {ref_path} - run `python -m intelliscore.cli train` first", file=sys.stderr)
            return 1
        engine = IntelliScoreEngine.from_artifacts(args.artifacts)
        results = [engine.assess(ev, mode=args.mode, evaluated_at="monitor") for ev in _read_jsonl(args.evidence)]
        rep = drift_report(load_reference(ref_path), assessment_columns(results))
        print(f"{len(results)} applications scored in Mode {args.mode.upper()} vs reference {rep['reference_version']}")
        print(f"investigate (PSI > {rep['thresholds']['psi_investigate']}): {', '.join(rep['alerts']) or 'none'}")
        print(f"monitor (PSI >= {rep['thresholds']['psi_monitor']}): {', '.join(rep['watch']) or 'none'}\n")
        print(f"{'column':32s} {'n':>6s} {'PSI':>8s} {'KS':>7s} {'miss_ref':>9s} {'miss_now':>9s}  status")
        for r in rep["columns"][: args.top]:
            psi = "-" if r["psi"] is None else f"{r['psi']:.4f}"
            ks = "-" if r["ks"] is None else f"{r['ks']:.4f}"
            print(f"{r['column']:32s} {r['n']:6d} {psi:>8s} {ks:>7s} {r['missing_rate_ref']:9.3f} {r['missing_rate_now']:9.3f}  {r['status']}")
        return 2 if rep["alerts"] else 0
    elif args.cmd == "serve":
        import uvicorn

        uvicorn.run("intelliscore.api:app", host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
