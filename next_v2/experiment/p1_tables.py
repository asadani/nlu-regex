"""P1/P3 final comparison: 142M verifier vs local LLMs (<=9B, Ollama) vs hosted reference (Haiku 5.5).

Every number is measured locally, with a document-level bootstrap (1000 resamples, seed 0).
- synthetic test: all 7 descriptions; verifier at its frozen offer threshold t=0.97
- dev, EDGAR (20 real executive offer letters, edgar_prep.py), CUAD test, FCC test: description d1 only
- FCC is scored three times: as labelled; "audited" (fcc_run.AUDIT_*: drop the unlabelled invoice,
  do not score advertiser-absent cases, which the hand check found to be label gaps); and "audited2",
  which also skips the 13 agency-absent test queries where an agency is printed (fcc_run.AUDIT2_AGENCY_GAPS)
LLM outputs are used as returned (no threshold). A document an LLM call failed on counts as "no answer".

    ~/.venvs/nlu-regex/bin/python p1_tables.py      # writes outputs/p1_tables.{json,md}
"""
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
sys.path.insert(0, str(HERE))
import cuad_run  # noqa: E402
import fcc_run  # noqa: E402
import llm_baseline as L  # noqa: E402
import score as offer_score  # noqa: E402

BOOT = 1000
SPLITS = ["test", "dev", "edgar", "cuad_test", "fcc_test", "fcc_test_audited", "fcc_test_audited2"]
LOCAL = ["qwen3.5-9b", "qwen3.5-4b", "ministral-3-8b", "gemma4-e4b"]
SIZE = {"qwen3.5-9b": "9B", "qwen3.5-4b": "4B", "ministral-3-8b": "8B", "gemma4-e4b": "4B eff."}


AUDIT = {"fcc_test": False, "fcc_test_audited": True, "fcc_test_audited2": "v2"}
FCC_SPLITS = tuple(AUDIT)


def read_jsonl(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def ev(preds, split, slots):
    if split.startswith("fcc"):
        return fcc_run.evaluate(preds, "fcc_test", 0.0, boot=BOOT, slots=slots, audit=AUDIT[split])
    if split.startswith("cuad"):
        return cuad_run.evaluate(preds, split, 0.0, boot=BOOT, slots=slots)
    return offer_score.evaluate(preds, split, slots=slots, boot=BOOT)


def row(system, kind, split, s, extra=None):
    ci = s.get("ci95", {})
    r = {"system": system, "kind": kind, "split": split, "recall": s["recall"], "worst": s["worst_slot_recall"],
         "absent_fp": s["fp_rate"], "f1": s["f1"], "ci95": ci}
    if "swap_n" in s:
        r["swap"] = f"{s['swap_both']}/{s['swap_n']}"
    r.update(extra or {})
    return r


def thresholded(preds, t):
    return {k: dict(v) for k, v in preds.items() if v["score"] >= t}


def verifier_rows():
    rows = []
    best = cuad_run.top_preds(read_jsonl(OUT / "verify_trained-small_typed_test.jsonl"))
    rows.append(row("142M verifier (offer-trained) t=0.97", "verifier", "test",
                    ev(thresholded(best, 0.97), "test", offer_score.SLOTS)))
    best = cuad_run.top_preds(read_jsonl(OUT / "verify_trained-small_typed_dev.jsonl"))
    rows.append(row("142M verifier (offer-trained) t=0.97", "verifier", "dev", ev(thresholded(best, 0.97), "dev", ["d1"])))
    edgar = OUT / "verify_trained-small_typed_edgar.jsonl"
    if edgar.exists():
        best = cuad_run.top_preds(read_jsonl(edgar))
        rows.append(row("142M verifier (offer-trained) t=0.97", "verifier", "edgar", ev(thresholded(best, 0.97), "edgar", ["d1"])))
    cr = json.loads((OUT / "cuad_results.json").read_text())
    p = cuad_run.system_preds("trained-cuad", "cuad_test")
    for label, t in (("main", cr["points"]["trained-cuad"]["threshold"]), ("fp10", cr["fp10"]["trained-cuad"]["threshold"])):
        rows.append(row(f"142M verifier (CUAD-trained) {label} t={t}", "verifier", "cuad_test",
                        cuad_run.evaluate(p, "cuad_test", t, boot=BOOT, slots=["d1"])))
    fr = json.loads((OUT / "fcc_results.json").read_text())
    for system, label in (("trained-fcc", "142M verifier (FCC-trained)"), ("rules", "keyword rules"), ("gliner", "GLiNER")):
        t = fr["points"][system]["threshold"]
        p = fcc_run.system_preds(system, "fcc_test")
        for split in FCC_SPLITS:
            rows.append(row(f"{label} t={t}", "verifier" if system == "trained-fcc" else "baseline", split,
                            fcc_run.evaluate(p, "fcc_test", t, boot=BOOT, slots=["d1"], audit=AUDIT[split])))
    return rows


def encoder_rows():
    """Off-the-shelf span extractors (GLiNER2.5-base, GLiFormer 0.4B v1.5) at thresholds chosen on calibration."""
    import systems
    rows = []
    names = {"gliner": "GLiNER2.5-base (0.2B)", "gliformer": "GLiFormer 0.4B v1.5 (0.8B)"}
    points = json.loads((OUT / "operating_points.json").read_text())
    for system, label in names.items():
        if system not in points:
            continue
        t = points[system]["threshold"]
        for split, slots in (("test", offer_score.SLOTS), ("dev", ["d1"]), ("edgar", ["d1"])):
            try:
                p = systems.at(systems.scored_preds(system, split), t)
            except FileNotFoundError:
                continue
            rows.append(row(f"{label} t={t}", "baseline", split, ev(p, split, slots)))
    cr = json.loads((OUT / "cuad_results.json").read_text())
    fr = json.loads((OUT / "fcc_results.json").read_text())
    for system, label in names.items():
        if system in cr["points"]:
            t = cr["points"][system]["threshold"]
            rows.append(row(f"{label} t={t}", "baseline", "cuad_test",
                            cuad_run.evaluate(cuad_run.system_preds(system, "cuad_test"), "cuad_test", t, boot=BOOT, slots=["d1"])))
        if system == "gliformer" and system in fr["points"]:  # GLiNER's FCC rows come from verifier_rows()
            t = fr["points"][system]["threshold"]
            p = fcc_run.system_preds(system, "fcc_test")
            for split in FCC_SPLITS:
                rows.append(row(f"{label} t={t}", "baseline", split,
                                fcc_run.evaluate(p, "fcc_test", t, boot=BOOT, slots=["d1"], audit=AUDIT[split])))
    return rows


def gen_rows():
    """Fine-tuned Qwen3-0.6B (gen_baseline.py): as returned (score >= 0.5, greedy did not answer null)
    and at the threshold frozen on calibration (operating_points.json)."""
    import systems
    rows = []
    key = "verify:gen_qwen3-0.6b_calibration"
    points = json.loads((OUT / "operating_points.json").read_text())
    ts = [("as returned", 0.5)] + ([("calibrated", points[key]["threshold"])] if key in points else [])
    for split, slots in (("test", offer_score.SLOTS), ("dev", ["d1"]), ("edgar", ["d1"])):
        path = OUT / f"gen_qwen3-0.6b_{split}.jsonl"
        if not path.exists():
            continue
        p = systems.verify_preds(path.stem, 0.0)
        for label, t in ts:
            rows.append(row(f"Qwen3-0.6B fine-tuned, {label} t={t}", "fine-tuned generative", split, ev(systems.at(p, t), split, slots)))
    return rows


def llm_rows():
    rows = []
    for path in sorted(OUT.glob("llm_*.jsonl")):
        name = path.stem[len("llm_"):]
        m = re.match(r"(ollama|openrouter)-(.+?)_(decide|extract)_(test|dev|edgar|cuad_test|fcc_test)$", name)
        if not m or "probe" in name:
            continue
        backend, model, role, split = m.groups()
        if backend == "ollama" and model not in LOCAL:
            continue
        preds, raw = L.preds_from(path)
        slots = sorted({r["slot"] for r in raw})
        secs = sorted(r["seconds"] for r in raw)
        kind = "local LLM" if backend == "ollama" else "hosted reference"
        label = f"{model} ({SIZE.get(model, 'hosted')}) {role}"
        extra = {"role": role, "model": model, "p50_s": statistics.median(secs), "calls": len(raw),
                 "cost": round(sum(r.get("cost") or 0 for r in raw), 4)}
        for sp in (FCC_SPLITS if split == "fcc_test" else [split]):
            rows.append(row(label, kind, sp, ev(preds, sp, slots), extra))
    return rows


def latency_rows():
    out = []
    v = json.loads((OUT / "latency.json").read_text()).get("typed+trained")
    if v:
        out.append({"system": "142M verifier (typed + trained), CPU", "p50_s": v["p50_ms"] / 1000, "p95_s": v["p95_ms"] / 1000,
                    "n": v["letters"]})
    for path in sorted(OUT.glob("llm_ollama-*-timing_*_test.jsonl")):
        m = re.match(r"llm_ollama-(.+)-timing_(decide|extract)_test$", path.stem)
        secs = sorted(r["seconds"] for r in read_jsonl(path))
        if m and secs:
            out.append({"system": f"{m.group(1)} ({SIZE.get(m.group(1), '')}) {m.group(2)}, GPU", "p50_s": statistics.median(secs),
                        "p95_s": secs[int(0.95 * (len(secs) - 1))], "n": len(secs)})
    return out


def fmt_ci(r, k):
    ci = r["ci95"].get({"absent_fp": "fp_rate"}.get(k, k))
    return f"{r[k]:.3f} [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else f"{r[k]:.3f}"


def main():
    rows = verifier_rows() + gen_rows() + encoder_rows() + llm_rows()
    order = {"verifier": 0, "fine-tuned generative": 1, "local LLM": 2, "hosted reference": 3, "baseline": 4}
    md = ["# P1/P3 comparison (measured locally, Apple M5 Pro 24 GB)", "",
          "Bootstrap 95% CIs over documents (synthetic: over letter families). Synthetic test uses all 7 descriptions; other splits use d1. "
          "LLM latency p50 is per call; the qwen runs shared the GPU with verifier training, so use the quiet-machine latency table at the end for comparisons.", ""]
    for split in SPLITS:
        rs = sorted([r for r in rows if r["split"] == split], key=lambda r: (order[r["kind"]], -r["f1"]))
        md += [f"## {split}", "", "| system | kind | recall | worst | absent FP | F1 | swap | p50 s |",
               "|---|---|---|---|---|---|---|---|"]
        for r in rs:
            md.append(f"| {r['system']} | {r['kind']} | {fmt_ci(r, 'recall')} | {r['worst']:.3f} | {fmt_ci(r, 'absent_fp')} | "
                      f"{fmt_ci(r, 'f1')} | {r.get('swap', '')} | {r.get('p50_s') and round(r['p50_s'], 1) or ''} |")
        md.append("")
    lat = latency_rows()
    if lat:
        md += ["## latency (quiet machine)", "",
               "Same 40 synthetic test letters, description d1, one call per letter covering all 13 fields. "
               "LLMs: Ollama on the M5 Pro GPU, model pre-loaded (run_timing.sh). Verifier: CPU, 4 threads, "
               "typed proposer + trained verifier, 96 letters (outputs/latency.json).", "",
               "| system | p50 s | p95 s | n |", "|---|---|---|---|"]
        md += [f"| {r['system']} | {r['p50_s']:.2f} | {r['p95_s']:.2f} | {r['n']} |" for r in lat]
        md.append("")
    (OUT / "p1_tables.json").write_text(json.dumps({"_note": __doc__.strip().splitlines()[0], "rows": rows,
                                                    "latency": lat}, indent=2) + "\n")
    (OUT / "p1_tables.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    sys.exit(main())
