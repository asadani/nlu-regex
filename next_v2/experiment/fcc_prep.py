"""P3: RealKIE FCC political-ad invoices -> look-alike role extraction slice.

Source: RealKIE (Townsend et al. 2024, arXiv 2403.20101), fcc_invoices.zip from Zenodo record
13327077, licence CC BY-NC 4.0 (labels and OCR). Official splits: train 221, val 75, test 74.
We use train for training, val as the calibration slice, test once.

Fields (document-level; every labelled mention counts as gold):
    advertiser        <-> agency                         (two organisations on the same invoice)
    gross_total       <-> net_amount_due <-> agency_commission   (three amounts on the same invoice)
Absent fields are natural: agency is missing in 89/370 invoices, commission in 79, etc.

Candidates (description-free, like the CUAD date regex):
    org    text segments of an OCR line, split at ':' / tabs / 2+ spaces, 3-80 chars with letters
    money  amounts with cents, e.g. 24,880.00 or $1,132.00

    ~/.venvs/nlu-regex/bin/python fcc_prep.py           # writes data/fcc_{train,cal,test}.jsonl
"""
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "data" / "realkie_raw" / "fcc" / "fcc_invoices"
LABELS = {"Advertiser": "advertiser", "Agency": "agency", "Gross Total": "gross_total",
          "Net Amount Due": "net_amount_due", "Agency Commission": "agency_commission"}
FIELDS = list(LABELS.values())
FTYPE = {"advertiser": "org", "agency": "org", "gross_total": "money", "net_amount_due": "money",
         "agency_commission": "money"}
SPLITS = {"train": "fcc_train", "val": "fcc_cal", "test": "fcc_test"}
MONEY = re.compile(r"(?<![\d.,])\(?\$?\s?\d{1,3}(?:,\d{3})*\.\d{2}\)?(?![\d])")
SEG = re.compile(r"[^\n\t:]+")


def candidates(text, ftype):
    """[(start, end, text)] sorted, de-duplicated."""
    out = set()
    if ftype == "money":
        for m in MONEY.finditer(text):
            s, e = m.span()
            v = m.group(0)
            # trim brackets, $ and spaces so the span is the number itself
            ls = len(v) - len(v.lstrip("($ "))
            rs = len(v) - len(v.rstrip(") "))
            out.add((s + ls, e - rs, text[s + ls:e - rs]))
    else:
        for m in SEG.finditer(text):
            for part in re.finditer(r"\S(?:.*?\S)?(?=\s{2,}|$)", m.group(0)):
                v = part.group(0).strip(" ,;")
                if 3 <= len(v) <= 80 and sum(c.isalpha() for c in v) >= 3 and len(v.split()) <= 10:
                    s = m.start() + part.start() + part.group(0).find(v)
                    out.add((s, s + len(v), v))
    return sorted(out)


def overlap_ok(s, e, gold):
    for g in gold:
        inter = min(e, g["end"]) - max(s, g["start"])
        if inter > 0 and (e - s) - inter <= 0.5 * (e - s):
            return True
    return False


def main():
    csv.field_size_limit(10 ** 9)
    stats = {}
    for raw, name in SPLITS.items():
        rows = list(csv.DictReader((RAW / f"{raw}.csv").open()))
        with (HERE / "data" / f"{name}.jsonl").open("w") as out:
            cov = {f: [0, 0] for f in FIELDS}
            ncand = {"org": 0, "money": 0}
            for r in rows:
                text = r["text"]
                did = Path(r["document_path"]).stem
                fields = {f: {"status": "absent", "values": []} for f in FIELDS}
                for l in json.loads(r["labels"]):
                    f = LABELS.get(l["label"])
                    if f:
                        assert text[l["start"]:l["end"]] == l["text"], (did, l)
                        fields[f]["status"] = "present"
                        fields[f]["values"].append({"start": l["start"], "end": l["end"], "text": l["text"]})
                cands = {t: candidates(text, t) for t in ("org", "money")}
                for t in cands:
                    ncand[t] += len(cands[t])
                for f in FIELDS:
                    if fields[f]["status"] == "present":
                        cov[f][1] += 1
                        cov[f][0] += any(overlap_ok(s, e, fields[f]["values"]) for s, e, _ in cands[FTYPE[f]])
                out.write(json.dumps({"doc_id": did, "family_id": did, "variant": "fcc", "split": name, "text": text,
                                      "fields": fields}, ensure_ascii=False) + "\n")
        stats[name] = {"docs": len(rows), "candidate_recall": {f: f"{a}/{n}" for f, (a, n) in cov.items()},
                       "absent": {f: sum(1 for _ in ()) for f in ()}, "candidates_per_doc": {t: round(v / len(rows), 1) for t, v in ncand.items()}}
        print(name, json.dumps(stats[name]))
    (HERE / "data" / "fcc_meta.json").write_text(json.dumps({"source": "RealKIE fcc_invoices, Zenodo 13327077, CC BY-NC 4.0",
                                                             "splits": stats}, indent=2) + "\n")


if __name__ == "__main__":
    sys.exit(main())
