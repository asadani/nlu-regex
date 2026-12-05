"""Build the second-annotator packet (GUIDE.md section 7) from the synthetic test split.

50 of the 96 test letters, stratified by variant (base / swap / absent) and length bucket, in a
seeded random order under neutral ids (L01-L50). The annotator labels all 13 fields of each letter
in packet/annotate.html, which needs no install and exports a JSON file. agreement.py compares that
file with the released labels.

    ~/.venvs/nlu-regex/bin/python make_packet.py      # writes packet/ and key.json

packet/ is what you send. key.json maps L-ids to doc_ids; keep it back until the labels are returned.
The letters are synthetic and already public (role-contrast-bench), so the packet holds no private
text, but it also means the gold labels are public: ask the annotator not to look them up.
"""
import json
import random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent  # next_v2
DATA = ROOT / "experiment" / "data"
FIELDS_JSON = ROOT / "annotation" / "fields.json"
N, SEED = 50, 7
SHARE = {"base": 17, "swap": 16, "absent": 17}


def load():
    docs = [json.loads(l) for l in (DATA / "test.jsonl").read_text().splitlines() if l.strip()]
    man = json.loads((DATA / "test_manifest.json").read_text())
    bucket = {f["family_id"]: f["length_bucket"] for f in man["families"]}
    return docs, bucket


def sample(docs, bucket):
    """Per variant, take letters round-robin over length buckets so each bucket keeps its share."""
    rng = random.Random(SEED)
    chosen = []
    for variant, k in SHARE.items():
        by_bucket = defaultdict(list)
        for d in docs:
            if d["variant"] == variant:
                by_bucket[bucket[d["family_id"]]].append(d)
        pools = [rng.sample(v, len(v)) for _, v in sorted(by_bucket.items())]
        total = sum(map(len, pools))
        # proportional allocation (largest remainder), then take the first n of each shuffled pool
        quota = [k * len(p) / total for p in pools]
        n = [int(q) for q in quota]
        for i in sorted(range(len(pools)), key=lambda i: quota[i] - n[i], reverse=True)[: k - sum(n)]:
            n[i] += 1
        for p, m in zip(pools, n):
            chosen += p[:m]
    assert len(chosen) == N and len({d["doc_id"] for d in chosen}) == N
    rng.shuffle(chosen)
    return chosen


def main():
    docs, bucket = load()
    chosen = sample(docs, bucket)
    spec = json.loads(FIELDS_JSON.read_text())
    fields = [{"name": k, "type": v["type"], "definition": v["descriptions"]["d1"]["text"],
               "notes": v["annotator_notes"]} for k, v in spec["fields"].items()]
    assert [f["name"] for f in fields] == list(docs[0]["fields"]), "field order differs from the data"
    letters = [{"id": f"L{i + 1:02d}", "text": d["text"]} for i, d in enumerate(chosen)]
    key = {"_note": "L-id -> test doc_id. Do not send with the packet.", "seed": SEED, "source": "experiment/data/test.jsonl",
           "letters": {l["id"]: {"doc_id": d["doc_id"], "variant": d["variant"], "length_bucket": bucket[d["family_id"]]}
                       for l, d in zip(letters, chosen)}}
    (HERE / "key.json").write_text(json.dumps(key, indent=1) + "\n")
    out = HERE / "packet"
    out.mkdir(exist_ok=True)
    page = (HERE / "annotate_template.html").read_text()
    payload = json.dumps({"fields": fields, "letters": letters}, ensure_ascii=False).replace("</", "<\\/")
    (out / "annotate.html").write_text(page.replace("/*__DATA__*/null", payload))
    cnt = defaultdict(int)
    for v in key["letters"].values():
        cnt[(v["variant"], v["length_bucket"])] += 1
    print(f"{len(letters)} letters, {sum(len(l['text'].split()) for l in letters)} words")
    for k in sorted(cnt):
        print(" ", *k, cnt[k])


if __name__ == "__main__":
    main()
