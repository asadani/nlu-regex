"""Score candidate occurrences with a clause verifier and cache the scores.

Candidates for (doc, description slot, field):
    gliner_topk  all occurrences of the k highest-scoring distinct values GLiNER returned for the field
    typed        all occurrences of values the description-free typed proposer found for the field's type
Each occurrence is shown to the verifier inside a ~400-character context window with the
candidate marked «like this», together with the caller's description. The verifier may
reject every candidate (no match).

Scorers:
    nli-base / nli-small  frozen NLI cross-encoders (entailment probability)
    decide                frozen GLiNER2.5-Decide, yes/no question over the passage
    trained:<dir>         cross-encoder fine-tuned by train_verifier.py

    ~/.venvs/nlu-regex/bin/python verify.py nli-base calibration --proposer gliner_topk
"""
import argparse
import json
import re
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE.parent / "annotation" / "fields.json").read_text())
FIELDS = list(SPEC["fields"])
FTYPE = {f: SPEC["fields"][f]["type"] for f in FIELDS}
SLOTS = ["d0", "d1", "d2", "d3", "d4", "d5", "d6"]
NLI = {"nli-base": ("cross-encoder/nli-deberta-v3-base", "6c749ce3425cd33b46d187e45b92bbf96ee12ec7"),
       "nli-small": ("cross-encoder/nli-deberta-v3-small", "fa2804872c3b4bd748f38c0185cc85775361e735")}
DECIDE = ("fastino/GLiNER2.5-Decide", "9d1bfb848cd16d93ee56ccbc59cd92bf0f284d90")
CTX = 200


def local_snapshot(repo, rev):
    """Folder of a partially cached snapshot (only the PyTorch files were downloaded)."""
    from huggingface_hub import hf_hub_download
    return str(Path(hf_hub_download(repo, "config.json", revision=rev, local_files_only=True)).parent)


def load_docs(split):
    if split == "dev":
        path = HERE.parent / "annotation" / "data" / "dev_pilot.jsonl"
    else:
        path = HERE / "data" / f"{split}.jsonl"
    return {r["doc_id"]: r for r in (json.loads(l) for l in path.read_text().splitlines() if l.strip())}


def occurrences(text, value):
    out, i = [], text.find(value)
    while i != -1:
        out.append((i, i + len(value)))
        i = text.find(value, i + 1)
    return out


def context(text, s, e, width=CTX):
    lo, hi = max(0, s - width), min(len(text), e + width)
    while 0 < lo < s and not text[lo - 1].isspace():  # don't start mid-word
        lo += 1
    while s < hi < len(text) and not text[hi].isspace():  # don't end mid-word
        hi -= 1
    return (text[lo:s] + "«" + text[s:e] + "»" + text[e:hi]).strip()


def candidates(proposer, docs, split, k=3, typed_min=0.1):
    """{(doc_id, slot, field): [(start, end, text)]}"""
    out = {}
    if proposer == "gliner_topk":
        rows = [json.loads(l) for l in (HERE / "outputs" / f"gliner_named_{split}.jsonl").read_text().splitlines()]
        for r in rows:
            text = docs[r["doc_id"]]["text"]
            by_field = {}
            for sp in r["spans"]:
                by_field.setdefault(sp["field"], {})
                by_field[sp["field"]][sp["text"]] = max(sp["score"], by_field[sp["field"]].get(sp["text"], 0))
            for f in FIELDS:
                vals = sorted(by_field.get(f, {}).items(), key=lambda kv: -kv[1])[:k]
                out[(r["doc_id"], r["slot"], f)] = sorted({(s, e, v) for v, _ in vals for s, e in occurrences(text, v)})
    elif proposer == "typed":
        rows = [json.loads(l) for l in (HERE / "outputs" / f"typed_{split}.jsonl").read_text().splitlines()]
        for r in rows:
            text = docs[r["doc_id"]]["text"]
            by_type = {}
            for sp in r["spans"]:
                if sp["score"] >= typed_min:
                    by_type.setdefault(sp["field"], set()).add(sp["text"])
            for slot in SLOTS:
                for f in FIELDS:
                    vals = by_type.get(FTYPE[f], set())
                    out[(r["doc_id"], slot, f)] = sorted({(s, e, v) for v in vals for s, e in occurrences(text, v)})
    else:
        raise ValueError(proposer)
    return out


def noun_phrase(d):
    d = d.strip().rstrip(".?")
    d = re.sub(r"^(please\s+)?(find|identify|extract|locate|get|tell me)\s+", "", d, flags=re.I)
    d = re.sub(r"^(what|which|who|where|when|how much)\s+(is|are|will|do|does)?\s*", "", d, flags=re.I)
    return d[0].lower() + d[1:] if d else d


def hypothesis(desc, cand):
    """Noun-phrase template; chosen over two alternatives on calibration (nli_templates.py)."""
    return f"«{cand}» is {noun_phrase(desc)}."


class NLIScorer:
    trunc = "only_first"  # premise = context

    def __init__(self, repo, rev, device):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from huggingface_hub import snapshot_download
        path = local_snapshot(repo, rev)
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.pos = labels.get("entailment", labels.get("label_1", 1))
        self.device = device
        self.params = sum(p.numel() for p in self.model.parameters())

    @torch.inference_mode()
    def score(self, pairs, bs=32):
        out = []
        for i in range(0, len(pairs), bs):
            chunk = pairs[i:i + bs]
            enc = self.tok([p for p, _ in chunk], [h for _, h in chunk], truncation=self.trunc, max_length=256,
                           padding=True, return_tensors="pt").to(self.device)
            logits = self.model(**enc).logits
            if logits.shape[-1] == 1:
                out += torch.sigmoid(logits[:, 0]).tolist()
            else:
                out += torch.softmax(logits, -1)[:, self.pos].tolist()
        return out


class TrainedScorer(NLIScorer):
    # input is (description, context); longest_first only differs from only_first when a single
    # context exceeds 256 tokens (CUAD underscore blanks); no synthetic input was truncated.
    trunc = "longest_first"

    def __init__(self, path, device):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
        self.pos, self.device = 1, device
        self.params = sum(p.numel() for p in self.model.parameters())


def trained_pairs(items):
    """Trained scorer input: (description, context) — no hypothesis template."""
    return [(desc, ctx) for ctx, desc, cand in items]


class DecideScorer:
    def __init__(self):
        from gliner2 import AutoExtractor
        from huggingface_hub import snapshot_download
        self.model = AutoExtractor.from_pretrained(local_snapshot(*DECIDE)).to("cpu").eval()
        self.params = sum(p.numel() for p in self.model.parameters())

    @torch.inference_mode()
    def score(self, items):
        out = []
        for ctx, desc, cand in items:
            q = f"The request is: {desc.strip()} Is «{cand}» the correct answer to the request, according to the passage?"
            res = self.model.classify_text(ctx, {"answer": {"labels": ["yes", "no"], "prompt": q}}, include_confidence=True)
            a = res["answer"]
            p = a["confidence"] if a["label"] == "yes" else 1 - a["confidence"]
            out.append(p)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scorer")
    ap.add_argument("split")
    ap.add_argument("--proposer", default="gliner_topk", choices=["gliner_topk", "typed"])
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--slots", nargs="*", default=SLOTS)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    docs = load_docs(args.split)
    cands = candidates(args.proposer, docs, args.split, k=args.k)
    if args.scorer in NLI:
        scorer = NLIScorer(*NLI[args.scorer], args.device)
    elif args.scorer == "decide":
        scorer = DecideScorer()
    elif args.scorer.startswith("trained:"):
        scorer = TrainedScorer(args.scorer.split(":", 1)[1], args.device)
    else:
        raise SystemExit(f"unknown scorer {args.scorer}")
    items, keys = [], []
    for (did, slot, f), cs in sorted(cands.items()):
        if slot not in args.slots:
            continue
        desc = SPEC["fields"][f]["descriptions"][slot]["text"]
        text = docs[did]["text"]
        for s, e, v in cs:
            items.append((context(text, s, e), desc, v))
            keys.append((did, slot, f, s, e, v))
    t0 = time.perf_counter()
    if args.scorer == "decide":
        scores = scorer.score(items)
    elif args.scorer.startswith("trained:"):
        scores = scorer.score(trained_pairs(items))
    else:
        scores = scorer.score([(ctx, hypothesis(desc, cand)) for ctx, desc, cand in items])
    secs = time.perf_counter() - t0
    name = args.scorer.split(":")[0] if not args.scorer.startswith("trained:") else "trained" + args.tag
    dest = HERE / "outputs" / f"verify_{name}_{args.proposer}_{args.split}.jsonl"
    with dest.open("w") as out:
        for (did, slot, f, s, e, v), sc in zip(keys, scores):
            out.write(json.dumps({"doc_id": did, "slot": slot, "field": f, "start": s, "end": e, "text": v,
                                  "score": round(float(sc), 5)}, ensure_ascii=False) + "\n")
    meta = {"scorer": args.scorer, "proposer": args.proposer, "k": args.k, "split": args.split, "pairs": len(items),
            "seconds": round(secs, 1), "device": args.device, "parameters": scorer.params, "context_chars": CTX}
    dest.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{dest.name}: {len(items)} pairs in {secs:.0f}s")


if __name__ == "__main__":
    main()
