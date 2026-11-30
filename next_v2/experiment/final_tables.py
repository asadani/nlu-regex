"""Final tables for REPORT.md: every system on test and dev at the thresholds frozen on
calibration, with family-bootstrap CIs, absent false matches by manifest cell, and grounding.

Grounding variants (PLAN C), on the same predicted value:
    native    the occurrence the system itself chose
    earliest  the earliest literal occurrence of the predicted string in the letter

    ~/.venvs/nlu-regex/bin/python final_tables.py
"""
import json
from pathlib import Path

from score import evaluate, load_split
from systems import at, scored_preds

HERE = Path(__file__).resolve().parent
POINTS = json.loads((HERE / "outputs" / "operating_points.json").read_text())


def split_name(system, split):
    return system.replace("_calibration", f"_{split}") if system.startswith("verify:") else system


def earliest(preds, split):
    docs, _ = load_split(split)
    out = {}
    for k, p in preds.items():
        if p is None:
            continue
        i = docs[k[0]]["text"].find(p["text"])
        out[k] = dict(p, start=i, end=i + len(p["text"])) if i >= 0 else p
    return out


def main():
    res = {}
    for split in ("test", "dev"):
        res[split] = {}
        for system, pt in POINTS.items():
            name = split_name(system, split)
            try:
                preds = at(scored_preds(name, split), pt["threshold"])
            except FileNotFoundError:
                print(f"missing {name} on {split}")
                continue
            s = evaluate(preds, split, boot=1000)
            s["grounding_earliest"] = evaluate(earliest(preds, split), split)["grounding"]
            s["threshold"] = pt["threshold"]
            s["floor_met_on_calibration"] = pt["rule"].startswith("highest")
            res[split][system] = s
            ci = s["ci95"]
            print(f"{split:5s} {system.replace('verify:verify_', ''):34s} R {s['recall']:.3f} [{ci['recall'][0]:.3f},{ci['recall'][1]:.3f}] "
                  f"worst {s['worst_slot_recall']:.3f} FP {s['fp_rate']:.3f} [{ci['fp_rate'][0]:.3f},{ci['fp_rate'][1]:.3f}] "
                  f"F1 {s['f1']:.3f} swap {s['swap_both']}/{s['swap_n']}", flush=True)
    (HERE / "outputs" / "final_tables.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
