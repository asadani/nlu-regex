"""Agreement between the second annotator and the released test labels (GUIDE.md section 7).

    ~/.venvs/nlu-regex/bin/python agreement.py labels-XX.json              # vs released labels
    ~/.venvs/nlu-regex/bin/python agreement.py labels-XX.json labels-YY.json   # two annotators

Reported before any adjudication:
- status: Cohen's kappa on present/absent over all (letter, field) pairs, overall and per field;
  pairs either side marked ambiguous are excluded from kappa and counted separately;
- entity: on pairs both sides call present, the share naming the same value (case, spacing and
  edge punctuation ignored);
- span: on the same pairs, the share with identical offsets, and the share where the annotator's
  span is an accepted occurrence (same string inside a gold evidence span, GUIDE.md 5.3).
Writes agreement.json and disagreements.csv (one row per disagreement, for adjudication) next to
the first labels file.
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent / "experiment" / "data" / "test.jsonl"


def norm(s):
    return re.sub(r"\s+", " ", s or "").strip(" \t\n.,;:'\"()[]").casefold()


def kappa(pairs):
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n / n
    return round((po - pe) / (1 - pe), 3) if pe < 1 else (1.0 if po == 1 else None)


def gold_labels(key):
    docs = {d["doc_id"]: d for d in map(json.loads, DATA.read_text().splitlines())}
    out, texts = {}, {}
    for lid, k in key["letters"].items():
        d = docs[k["doc_id"]]
        texts[lid] = d["text"]
        out[lid] = {}
        for f, x in d["fields"].items():
            v = x["values"][0] if x["status"] == "present" and x["values"] else None
            out[lid][f] = {"status": x["status"], "start": v["start"] if v else -1, "end": v["end"] if v else -1,
                           "text": v["text"] if v else "", "evidence": x.get("evidence", [])}
    return out, texts


def accepted(a, g, text):
    """GUIDE 5.3: the gold value, or the same string at another occurrence inside a gold evidence span."""
    if (a["start"], a["end"]) == (g["start"], g["end"]):
        return True
    return text[a["start"]:a["end"]] == g["text"] and any(e["start"] <= a["start"] and a["end"] <= e["end"] for e in g.get("evidence", []))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("other", nargs="?", help="a second annotator's file; default: the released labels")
    ap.add_argument("--key", default=str(HERE / "key.json"))
    args = ap.parse_args()
    key = json.loads(Path(args.key).read_text())
    gold, texts = gold_labels(key)
    A = json.loads(Path(args.labels).read_text())
    if args.other:
        B = json.loads(Path(args.other).read_text())
        b_name, b_labels, b_is_gold = B.get("annotator", "B"), B["labels"], False
    else:
        b_name, b_labels, b_is_gold = "released labels", gold, True
    a_name = A.get("annotator", "A")
    fields = list(next(iter(gold.values())))

    status_pairs, by_field = [], defaultdict(list)
    ambiguous, missing = [], []
    both_present = entity_same = span_same = span_accepted = 0
    field_entity = defaultdict(lambda: [0, 0])
    rows = []
    for lid in key["letters"]:
        text = texts[lid]
        for f in fields:
            a = A["labels"].get(lid, {}).get(f, {})
            b = b_labels.get(lid, {}).get(f, {})
            sa, sb = a.get("status"), b.get("status")
            if not sa or not sb:
                missing.append((lid, f, "A" if not sa else "B"))
                continue
            ctx = ""
            if sa == "ambiguous" or sb == "ambiguous":
                ambiguous.append({"letter": lid, "field": f, "a": sa, "b": sb, "note": a.get("note", "") or b.get("note", "")})
                rows.append((lid, f, "ambiguous", sb, b.get("text", ""), sa, a.get("text", ""), a.get("note", ""), ctx))
                continue
            status_pairs.append((sa, sb))
            by_field[f].append((sa, sb))
            if sa != sb:
                rows.append((lid, f, "status", sb, b.get("text", ""), sa, a.get("text", ""), a.get("note", ""), ctx))
                continue
            if sa != "present":
                continue
            both_present += 1
            field_entity[f][1] += 1
            same_ent = norm(a["text"]) == norm(b["text"])
            entity_same += same_ent
            field_entity[f][0] += same_ent
            span_same += (a["start"], a["end"]) == (b["start"], b["end"])
            ok = accepted(a, b, text) if b_is_gold else (a["start"], a["end"]) == (b["start"], b["end"])
            span_accepted += ok
            if not same_ent:
                kind = "entity"
            elif not ok:
                kind = "span"
            else:
                continue
            lo = max(0, min(a["start"], b["start"]) - 60)
            ctx = " ".join(text[lo:max(a["end"], b["end"]) + 60].split())
            rows.append((lid, f, kind, sb, b["text"], sa, a["text"], a.get("note", ""), ctx))

    res = {
        "a": a_name, "b": b_name, "letters": len(key["letters"]), "pairs_compared": len(status_pairs),
        "status_kappa": kappa(status_pairs),
        "status_agreement": round(sum(x == y for x, y in status_pairs) / len(status_pairs), 3) if status_pairs else None,
        "status_confusion": {f"{x}->{y}": c for (x, y), c in sorted(Counter(status_pairs).items())},
        "status_kappa_by_field": {f: kappa(p) for f, p in by_field.items()},
        "both_present": both_present,
        "entity_agreement": round(entity_same / both_present, 3) if both_present else None,
        "entity_agreement_by_field": {f: round(s / n, 3) for f, (s, n) in field_entity.items() if n},
        "span_exact": round(span_same / both_present, 3) if both_present else None,
        "span_accepted_occurrence": round(span_accepted / both_present, 3) if both_present and b_is_gold else None,
        "ambiguous": len(ambiguous), "missing": len(missing),
        "disagreements": Counter(r[2] for r in rows),
    }
    out = Path(args.labels).resolve().parent
    (out / "agreement.json").write_text(json.dumps(res, indent=1) + "\n")
    with (out / "disagreements.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["letter", "doc_id", "field", "kind", f"{b_name} status", f"{b_name} value", f"{a_name} status",
                    f"{a_name} value", f"{a_name} note", "context", "adjudication"])
        for r in rows:
            w.writerow([r[0], key["letters"][r[0]]["doc_id"], *r[1:], ""])
    print(json.dumps(res, indent=1))
    if missing:
        print(f"note: {len(missing)} (letter, field) pairs unlabelled on one side were skipped")


if __name__ == "__main__":
    main()
