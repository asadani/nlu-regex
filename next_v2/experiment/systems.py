"""Turn cached engine outputs into single-valued predictions for every system compared.

Systems (all take a threshold; predictions below it become "no match"):
    rules            keyword-in-clause rules over typed candidates; ignores the description
    gliner           top GLiNER span for the field
    gliformer        top GLiFormer 0.4B v1.5 span for the field (gliformer_run.py)
    calon            top CalOn span for the field
    agree            GLiNER and CalOn return the same value; CalOn's occurrence is cited
    hybrid           GLiNER's value, accepted on CalOn's score for that value; CalOn's occurrence cited
    verify:<cache>   best-scoring candidate occurrence from a verify.py cache
"""
import json
import re
from pathlib import Path

from score import FIELDS, SLOTS, load_rows, load_split, top_span_preds

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE.parent / "annotation" / "fields.json").read_text())
FTYPE = {f: SPEC["fields"][f]["type"] for f in FIELDS}

# Keywords come from the field definitions and the G1 (calibration/train) templates only.
# The author also reviewed the G2 test pool, so the rule baseline's test score is an
# optimistic upper bound; keywords seen only in G2 were removed on 2026-11-29.
KEYWORDS = {
    "employer": ["employ", "appoint", "payroll", "employing entity", "employer"],
    "recruitment_agency": ["agency", "recruit", "search firm", "sourced", "placement", "consultant", "introduced"],
    "hiring_manager": ["report to", "reporting manager", "reports to", "supervisor", "led by", "reviewed by", "assign"],
    "signatory": ["sincerely", "regards", "signed", "signatory"],
    "acceptance_deadline": ["accept", "valid until", "lapse", "sign and return", "countersigned", "signed copy", "signed letter"],
    "document_deadline": ["document", "verification", "certificate", "paperwork"],
    "joining_bonus": ["joining bonus", "sign-on", "signing bonus", "one-time", "one time"],
    "relocation_allowance": ["relocation", "moving", "shifting", "move"],
    "candidate": ["dear"],
    "start_date": ["joining", "join on", "start", "first working day", "commence", "first day"],
    "base_salary": ["base salary", "fixed", "basic"],
    "annual_ctc": ["ctc", "cost to company", "total"],
    "work_location": ["based", "office", "work", "location"],
}


def clause_bounds(text, s, e):
    lo = max(text.rfind("\n", 0, s), max(text.rfind(". ", 0, s), -1)) + 1
    nl, dot = text.find("\n", e), text.find(". ", e)
    ends = [x for x in (nl, dot) if x != -1]
    return lo, (min(ends) + 1 if ends else len(text))


def rules_preds(split, typed_min=0.1):
    docs, _ = load_split(split)
    rows = {r["doc_id"]: r for r in load_rows(f"typed_{split}")}
    preds = {}
    for did, doc in docs.items():
        text = doc["text"]
        vals = {}
        for sp in rows[did]["spans"]:
            if sp["score"] >= typed_min:
                vals.setdefault(sp["field"], set()).add(sp["text"])
        first_line_end = text.find("\n")
        for f in FIELDS:
            best = None
            for v in vals.get(FTYPE[f], ()):
                i = text.find(v)
                while i != -1:
                    s, e = i, i + len(v)
                    lo, hi = clause_bounds(text, s, e)
                    clause = text[lo:hi].lower()
                    if f == "signatory":
                        clause = text[max(0, text.rfind("\n\n", 0, max(0, s - 1)) - 40):hi].lower()
                    hit = [k for k in KEYWORDS[f] if k in clause]
                    score = 1.0 if hit else 0.0
                    if f == "employer" and s < first_line_end and not hit:
                        score = 0.9  # organisation printed as letterhead
                    if score and (best is None or score > best[0] or (score == best[0] and s < best[1])):
                        best = (score, s, e, v)
                    i = text.find(v, i + 1)
            for slot in SLOTS:
                if best:
                    preds[(did, slot, f)] = {"start": best[1], "end": best[2], "text": best[3], "score": best[0]}
    return preds


def engine_preds(engine, split, threshold):
    return top_span_preds(load_rows(f"{engine}_named_{split}"), threshold)


def agree_preds(split, tg, tc):
    g, c = engine_preds("gliner", split, tg), engine_preds("calon", split, tc)
    return {k: dict(c[k], score=min(g[k]["score"], c[k]["score"])) for k in g if k in c and g[k]["text"] == c[k]["text"]}


def hybrid_preds(split, threshold):
    """GLiNER proposes the value (higher recall); CalOn's best score for that exact value decides
    acceptance, and CalOn's occurrence is the citation (better grounding in the pilot)."""
    g = engine_preds("gliner", split, 0.0)
    calon = load_rows(f"calon_named_{split}")
    out = {}
    for r in calon:
        best = {}
        for sp in r["spans"]:
            key = (r["doc_id"], r["slot"], sp["field"])
            if key in g and sp["text"] == g[key]["text"] and (key not in best or sp["score"] > best[key]["score"]):
                best[key] = sp
        for key, sp in best.items():
            if sp["score"] >= threshold:
                out[key] = {"start": sp["start"], "end": sp["end"], "text": sp["text"], "score": sp["score"]}
    return out


def verify_preds(cache, threshold):
    best = {}
    for line in (HERE / "outputs" / f"{cache}.jsonl").read_text().splitlines():
        r = json.loads(line)
        key = (r["doc_id"], r["slot"], r["field"])
        if key not in best or (r["score"], -r["start"]) > (best[key]["score"], -best[key]["start"]):
            best[key] = r
    return {k: {"start": r["start"], "end": r["end"], "text": r["text"], "score": r["score"]}
            for k, r in best.items() if r["score"] >= threshold}


def scored_preds(system, split):
    """All predictions at threshold 0 with their scores, for offline threshold sweeps."""
    if system == "rules":
        return rules_preds(split)
    if system in ("gliner", "calon", "gliformer"):
        return engine_preds(system, split, 0.0)
    if system == "hybrid":
        return hybrid_preds(split, 0.0)
    if system.startswith("verify:"):
        return verify_preds(system.split(":", 1)[1], 0.0)
    raise ValueError(system)


def at(preds, threshold):
    return {k: v for k, v in preds.items() if v["score"] >= threshold}
