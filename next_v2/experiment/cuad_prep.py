"""CUAD v1 (Hendrycks et al., NeurIPS 2021 Datasets; CC BY 4.0) -> look-alike date slice.

Fields: agreement_date ("Agreement Date") and effective_date ("Effective Date"), a same-type,
different-role pair; Effective Date is absent in about a third of contracts. Other CUAD
categories are clause-length answers or multi-valued (Parties) and are out of scope for a
single-span extractor.

Splits (by contract): CUAD's official test (102 contracts) is the test set. CUAD's official
train (408) is split 80/20 with seed 0 into cuad_train (verifier training) and cuad_cal
(threshold selection, frozen before test).

Candidates: a broad date-phrase regex (includes blank templates such as "____ day of ____, 2015",
which CUAD labels as agreement dates). Match rule used everywhere for CUAD: a predicted span is
correct if it lies inside a gold answer span (gold answers can be whole clauses), "contained";
exact-span equality is also reported.

    ~/.venvs/nlu-regex/bin/python cuad_prep.py
"""
import hashlib
import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "data" / "cuad_raw"
CATS = {"Agreement Date": "agreement_date", "Effective Date": "effective_date"}

MON = (r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
       r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?")
BLANK = r"(?:_{2,}|\[\s*\]|\[_+\])"
ORD = r"\(?\d{1,2}\s?(?:s\s?t|n\s?d|r\s?d|t\s?h)?\)?"
YEAR = r"(?:19|20)\d{2}"
DATE = re.compile(
    rf"(?:"
    rf"(?:{ORD}|{BLANK})?\s*day\s+of\s+(?:{MON}|{BLANK})?\s*,?\s*{YEAR}"      # 6th day of April, 1999 / ___ day of ___, 2015
    rf"|{MON}\s+\d{{1,2}}(?:st|nd|rd|th)?\s*,?\s*{YEAR}"                       # April 6, 1999 / May 3,2006
    rf"|\d{{1,2}}(?:st|nd|rd|th)?\s+{MON},?\s+{YEAR}"                          # 6 April 1999
    rf"|{MON}\s*,?\s+{YEAR}"                                                    # April, 1999
    rf"|{BLANK}\s*,?\s*{YEAR}"                                                  # ________, 1996
    rf"|\b\d{{1,2}}[/-]\d{{1,2}}[/-]\d{{2,4}}\b|\b\d{{4}}-\d{{2}}-\d{{2}}\b"     # 9/24/2018, 3-31-16, 2018-09-24
    rf")", re.I)


def cat_of(qid):
    return re.sub(r"_\d+$", "", qid.split("__")[-1])


def convert(contracts, split):
    docs = []
    for c in contracts:
        p = c["paragraphs"][0]
        text = p["context"]
        fields = {f: {"status": "absent", "values": []} for f in CATS.values()}
        for q in p["qas"]:
            f = CATS.get(cat_of(q["id"]))
            if f and q["answers"]:
                vals = {(a["answer_start"], a["answer_start"] + len(a["text"])) for a in q["answers"]}
                fields[f] = {"status": "present",
                             "values": [{"start": s, "end": e, "text": text[s:e]} for s, e in sorted(vals)]}
        docs.append({"doc_id": c["title"], "family_id": c["title"], "variant": "cuad", "split": split,
                     "text": text, "fields": fields})
    return docs


def candidates(text):
    out = []
    for m in DATE.finditer(text):
        s, e = m.span()
        while s < e and text[s] in " ,(":
            s += 1
        while e > s and text[e - 1] in " ,.(":
            e -= 1
        out.append((s, e, text[s:e]))
    return sorted(set(out))


def contained(s, e, gold):
    return any(g["start"] <= s and e <= g["end"] for g in gold)


def main():
    train = json.loads((RAW / "train_separate_questions.json").read_text())["data"]
    test = json.loads((RAW / "test.json").read_text())["data"]
    rng = random.Random(0)
    idx = list(range(len(train)))
    rng.shuffle(idx)
    cut = int(0.8 * len(idx))
    splits = {"cuad_train": [train[i] for i in sorted(idx[:cut])],
              "cuad_cal": [train[i] for i in sorted(idx[cut:])],
              "cuad_test": test}
    meta = {"source": "https://github.com/TheAtticusProject/cuad/raw/main/data.zip",
            "data_zip_sha256": hashlib.sha256((RAW / "data.zip").read_bytes()).hexdigest(),
            "license": "CC BY 4.0", "splits": {}}
    for name, cs in splits.items():
        docs = convert(cs, name)
        with (HERE / "data" / f"{name}.jsonl").open("w") as out:
            for d in docs:
                out.write(json.dumps(d, ensure_ascii=False) + "\n")
        st = {"contracts": len(docs)}
        for f in CATS.values():
            pres = [d for d in docs if d["fields"][f]["status"] == "present"]
            hit = sum(any(contained(s, e, d["fields"][f]["values"]) for s, e, _ in candidates(d["text"])) for d in pres)
            st[f] = {"present": len(pres), "absent": len(docs) - len(pres), "candidate_recall": f"{hit}/{len(pres)}"}
        st["candidates_per_contract_mean"] = round(sum(len(candidates(d["text"])) for d in docs) / len(docs), 1)
        meta["splits"][name] = st
        print(name, json.dumps(st))
    (HERE / "data" / "cuad_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
