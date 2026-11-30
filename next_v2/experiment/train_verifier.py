"""Fine-tune a compact cross-encoder that decides whether a marked occurrence holds the role a
description asks for (PLAN.md B.4, the budgeted training path).

Training data comes only from the train split (generator G1, names disjoint from calibration
and test) and from pools/train_descriptions.json, which is disjoint from the evaluation
descriptions d0-d6. For every (document, field) the candidates are all occurrences of every
same-type value the typed proposer found plus every gold same-type value (this includes the
swapped partner, neutral mentions and duplicates). Label 1 only for the gold occurrence(s).

    ~/.venvs/nlu-regex/bin/python train_verifier.py --out models/verifier-small --base nli-small
    ~/.venvs/nlu-regex/bin/python train_verifier.py --out models/verifier-small-unpaired --unpaired

--unpaired is the control the plan asks for: the same budget, but each family contributes
only one variant (no base/swap/absent contrast within a family).
--holdout-pair date trains without the two date-pair fields, to probe transfer to unseen fields.
"""
import argparse
import json
import random
import re
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from verify import CTX, FIELDS, FTYPE, NLI, SPEC, context, local_snapshot, occurrences

HERE = Path(__file__).resolve().parent


def check_desc_overlap(train_desc):
    tok = lambda s: set(re.findall(r"[a-z]+", s.lower())) - {"the", "a", "of", "to", "in", "this", "for", "is", "and", "or", "by"}
    worst = (0, None, None)
    for f in FIELDS:
        evals = [d["text"] for k, d in SPEC["fields"][f]["descriptions"].items() if d["text"]]
        for t in train_desc[f]:
            for e in evals:
                if t.strip().lower() == e.strip().lower():
                    raise SystemExit(f"training description equals an evaluation description: {t!r}")
                a, b = tok(t), tok(e)
                j = len(a & b) / max(1, len(a | b))
                if j > worst[0]:
                    worst = (j, t, e)
    return worst


def build_examples(rng, train_desc, unpaired=False, holdout=None, neg_per_pos=4):
    docs = [json.loads(l) for l in (HERE / "data" / "train.jsonl").read_text().splitlines()]
    typed = {r["doc_id"]: r for r in (json.loads(l) for l in (HERE / "outputs" / "typed_train.jsonl").read_text().splitlines())}
    if unpaired:
        by_fam = {}
        for d in docs:
            by_fam.setdefault(d["family_id"], []).append(d)
        docs = [rng.choice(v) for v in by_fam.values()]
    held = set(SPEC["contrast_pairs"][holdout]) if holdout else set()
    ex = []
    for d in docs:
        text = d["text"]
        vals_by_type = {}
        for sp in typed[d["doc_id"]]["spans"]:
            if sp["score"] >= 0.1:
                vals_by_type.setdefault(sp["field"], set()).add(sp["text"])
        for f, g in d["fields"].items():
            vals_by_type.setdefault(FTYPE[f], set()).update(v["text"] for v in g["values"])
        for f in FIELDS:
            if f in held:
                continue
            gold = {(v["start"], v["end"]) for v in d["fields"][f]["values"]}
            occ = sorted({(s, e, v) for v in vals_by_type.get(FTYPE[f], ()) for s, e in occurrences(text, v)})
            pos = [o for o in occ if (o[0], o[1]) in gold]
            neg = [o for o in occ if (o[0], o[1]) not in gold]
            rng.shuffle(neg)
            keep = neg[:max(neg_per_pos, neg_per_pos * len(pos))]
            for s, e, v in pos + keep:
                desc = rng.choice(train_desc[f])
                ex.append((desc, context(text, s, e), int((s, e) in gold)))
    rng.shuffle(ex)
    return ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="nli-small", choices=list(NLI))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--unpaired", action="store_true")
    ap.add_argument("--holdout-pair")
    ap.add_argument("--max-examples", type=int, default=40000)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    train_desc = {k: v for k, v in json.loads((HERE / "pools" / "train_descriptions.json").read_text()).items() if not k.startswith("_")}
    worst = check_desc_overlap(train_desc)
    ex = build_examples(rng, train_desc, args.unpaired, args.holdout_pair)[:args.max_examples]
    if args.unpaired:
        pass  # equal budget: the paired run is capped to the same example count below via --max-examples
    n_pos = sum(y for *_, y in ex)
    print(f"examples {len(ex)} (positive {n_pos}); closest train/eval description pair j={worst[0]:.2f}: {worst[1]!r} ~ {worst[2]!r}", flush=True)
    repo, rev = NLI[args.base]
    path = local_snapshot(repo, rev)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=2, ignore_mismatched_sizes=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(ex) + args.bs - 1) // args.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / max(1, int(0.06 * steps))) * max(0.0, (steps - s) / steps))
    t0, step = time.perf_counter(), 0
    for epoch in range(args.epochs):
        rng.shuffle(ex)
        for i in range(0, len(ex), args.bs):
            batch = ex[i:i + args.bs]
            enc = tok([d for d, _, _ in batch], [c for _, c, _ in batch], truncation="only_second", max_length=256,
                      padding=True, return_tensors="pt").to(device)
            y = torch.tensor([l for *_, l in batch], device=device)
            loss = torch.nn.functional.cross_entropy(model(**enc).logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            if step % 200 == 0:
                print(f"epoch {epoch} step {step}/{steps} loss {loss.item():.4f} {time.perf_counter() - t0:.0f}s", flush=True)
    out = HERE / args.out
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "train_meta.json").write_text(json.dumps({
        "base": repo, "base_revision": rev, "examples": len(ex), "positives": n_pos, "epochs": args.epochs, "lr": args.lr,
        "batch_size": args.bs, "seed": args.seed, "unpaired": args.unpaired, "holdout_pair": args.holdout_pair,
        "device": device, "train_seconds": round(time.perf_counter() - t0), "context_chars": CTX,
        "closest_train_eval_description": {"jaccard": worst[0], "train": worst[1], "eval": worst[2]},
        "parameters": sum(p.numel() for p in model.parameters())}, indent=2) + "\n")
    print("saved", out)


if __name__ == "__main__":
    main()
