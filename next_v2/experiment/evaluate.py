"""Choose operating points on calibration, freeze them, then score the other splits.

Selection rule (fixed before any test scoring; PLAN.md B "Proposed selection rule"):
  1. For each system, sweep the acceptance threshold on the calibration split.
  2. Keep thresholds whose worst-description recall (strict, pooled over fields) is at least
     FLOOR. Among those, pick the highest threshold (fewest absent false matches).
  3. If no threshold reaches FLOOR, pick the threshold with the best worst-description F1 and
     flag the system as below the floor.
The chosen thresholds are written to outputs/operating_points.json and reused unchanged.

    ~/.venvs/nlu-regex/bin/python evaluate.py select --systems rules gliner calon hybrid ...
    ~/.venvs/nlu-regex/bin/python evaluate.py score test
"""
import argparse
import json
from pathlib import Path

from score import SLOTS, evaluate
from systems import at, scored_preds

HERE = Path(__file__).resolve().parent
POINTS = HERE / "outputs" / "operating_points.json"
FLOOR = 0.90
# t = 0 (accept every candidate, never abstain) is excluded: it is not an operating point for an
# abstaining system. Amended 2026-11-29 on calibration, before any test scoring, after the floor
# rule picked t = 0 for two verifiers (absent FP rate 1.0).
GRID = [round(x / 100, 2) for x in range(1, 100)] + [0.995, 0.999, 0.9999]


def sweep(system, split="calibration"):
    preds = scored_preds(system, split)
    rows = []
    for t in GRID:
        s = evaluate(at(preds, t), split)
        worst_f1 = min(v["f1"] for v in s["per_slot"].values())
        rows.append({"threshold": t, "recall": s["recall"], "fp_rate": s["fp_rate"], "f1": s["f1"],
                     "worst_slot_recall": s["worst_slot_recall"], "worst_slot_f1": worst_f1,
                     "swap_both": s["swap_both"] / max(1, s["swap_n"])})
    return rows


def choose(rows):
    ok = [r for r in rows if r["worst_slot_recall"] >= FLOOR]
    if ok:
        return dict(max(ok, key=lambda r: r["threshold"]), rule=f"highest threshold with worst-description recall >= {FLOOR}")
    return dict(max(rows, key=lambda r: (r["worst_slot_f1"], r["threshold"])), rule="floor unreachable: best worst-description F1")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("select")
    s1.add_argument("--systems", nargs="+", required=True)
    s2 = sub.add_parser("score")
    s2.add_argument("split")
    s2.add_argument("--systems", nargs="*")
    s2.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    if args.cmd == "select":
        points = json.loads(POINTS.read_text()) if POINTS.exists() else {}
        sweeps = {}
        for system in args.systems:
            rows = sweep(system)
            sweeps[system] = rows
            points[system] = choose(rows)
            p = points[system]
            print(f"{system:40s} t={p['threshold']:<7} recall {p['recall']:.3f} worst-desc {p['worst_slot_recall']:.3f} "
                  f"absent FP {p['fp_rate']:.3f} F1 {p['f1']:.3f}  [{p['rule']}]", flush=True)
        POINTS.write_text(json.dumps(points, indent=2) + "\n")
        old = json.loads((HERE / "outputs" / "calibration_sweeps.json").read_text()) if (HERE / "outputs" / "calibration_sweeps.json").exists() else {}
        old.update(sweeps)
        (HERE / "outputs" / "calibration_sweeps.json").write_text(json.dumps(old) + "\n")
    else:
        points = json.loads(POINTS.read_text())
        systems = args.systems or list(points)
        results = {}
        for system in systems:
            t = points[system]["threshold"]
            s = evaluate(at(scored_preds(system, args.split), t), args.split, boot=args.boot)
            results[system] = dict(s, threshold=t)
            ci = s.get("ci95", {})
            print(f"{system:40s} t={t:<7} recall {s['recall']:.3f} {tuple(round(x, 3) for x in ci.get('recall', ()))} "
                  f"worst-desc {s['worst_slot_recall']:.3f} ({s['worst_slot']}) absent FP {s['absent_fp']}/{s['absent']} "
                  f"={s['fp_rate']:.3f} F1 {s['f1']:.3f} swap {s['swap_both']}/{s['swap_n']}", flush=True)
        dest = HERE / "outputs" / f"results_{args.split}.json"
        old = json.loads(dest.read_text()) if dest.exists() else {}
        old.update(results)
        dest.write_text(json.dumps(old, indent=2) + "\n")


if __name__ == "__main__":
    main()
