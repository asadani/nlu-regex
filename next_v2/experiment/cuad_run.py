"""Run the look-alike date experiment on CUAD (see cuad_prep.py).

    P=~/.venvs/nlu-regex/bin/python
    $P cuad_run.py gliner cuad_cal ; $P cuad_run.py gliner cuad_test
    $P cuad_run.py train                                  # verifier fine-tuned on cuad_train
    $P cuad_run.py verify trained:models/verifier-cuad cuad_cal --tag=-cuad   (and cuad_test)
    $P cuad_run.py verify trained:models/verifier-small cuad_cal --tag=-offer (zero-shot transfer)
    $P cuad_run.py verify nli-base cuad_cal ; $P cuad_run.py verify decide cuad_cal
    $P cuad_run.py eval

Match rule (gold answers are sometimes whole clauses): a prediction is correct if it overlaps a
gold answer span and at most half of its characters fall outside that span ("overlap"). Exact
span equality is reported as "strict". Thresholds are chosen on cuad_cal with the same floor
rule as the synthetic experiment (worst-description recall >= 0.90, else best worst-description
F1) and frozen before cuad_test is scored.
"""
import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch

from cuad_prep import candidates
from verify import CTX, NLI, DecideScorer, NLIScorer, TrainedScorer, context, hypothesis, local_snapshot

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
FIELDS = ["agreement_date", "effective_date"]
# Evaluation descriptions, fixed before any CUAD scoring. d1 is CUAD's own category definition.
DESC = {
    "agreement_date": {"d0": "agreement date",
                       "d1": "The date of the contract",
                       "d2": "The date on which the parties signed or entered into this agreement."},
    "effective_date": {"d0": "effective date",
                       "d1": "The date when the contract is effective",
                       "d2": "The date from which this agreement takes effect and its obligations begin to apply."},
}
SLOTS = ["d0", "d1", "d2"]
# Training descriptions for the CUAD-trained verifier, disjoint from DESC.
TRAIN_DESC = {
    "agreement_date": ["contract date", "When was this agreement made?", "date the agreement is dated",
                       "the execution date stated for this contract"],
    "effective_date": ["commencement date of the agreement", "When does this contract come into force?",
                       "date the agreement becomes operative", "start date of the contract's effect"],
}
FLOOR = 0.90
GRID = [round(x / 100, 2) for x in range(1, 100)] + [0.995, 0.999]


def load(split):
    return {d["doc_id"]: d for d in (json.loads(l) for l in (HERE / "data" / f"{split}.jsonl").read_text().split("\n") if l.strip())}  # not splitlines(): texts contain U+2028


# ---------- engines ----------
def run_gliner(split):
    from gliner2 import AutoExtractor
    from run_engines import CHECKPOINTS, windows
    docs = load(split)
    torch.set_num_threads(4)
    model = AutoExtractor.from_pretrained(local_snapshot(*CHECKPOINTS["gliner"])).to("cpu").eval()
    dest = OUT / f"cuad_gliner_{split}.jsonl"
    t0 = time.perf_counter()
    with torch.inference_mode(), dest.open("w") as out:
        for did, d in docs.items():
            text = d["text"]
            wins = windows(text, 300)
            for slot in SLOTS:
                types = {f: DESC[f][slot] for f in FIELDS}
                spans = []
                for off, chunk in wins:
                    res = model.extract_entities(chunk, types, threshold=0.05, include_spans=True, include_confidence=True)
                    for lab, rs in res["entities"].items():
                        for r in rs:
                            s, e = r["start"] + off, r["end"] + off
                            spans.append({"field": lab, "start": s, "end": e, "text": text[s:e], "score": round(float(r["confidence"]), 5)})
                out.write(json.dumps({"doc_id": did, "slot": slot, "windows": len(wins), "spans": spans}, ensure_ascii=False) + "\n")
    print(f"{dest.name}: {len(docs)} contracts in {time.perf_counter() - t0:.0f}s")


# ---------- verifiers ----------
def run_verify(scorer_name, split, tag):
    docs = load(split)
    keys, items = [], []
    for did, d in docs.items():
        text = d["text"]
        for s, e, v in candidates(text):
            ctx = context(text, s, e)
            for f in FIELDS:
                for slot in SLOTS:
                    keys.append((did, slot, f, s, e, v))
                    items.append((ctx, DESC[f][slot], v))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    t0 = time.perf_counter()
    if scorer_name.startswith("trained:"):
        sc = TrainedScorer(scorer_name.split(":", 1)[1], device)
        scores = sc.score([(desc, ctx) for ctx, desc, _ in items])
        name = "trained" + tag
    elif scorer_name == "decide":
        sc = DecideScorer()
        scores = sc.score(items)
        name = "decide"
    else:
        sc = NLIScorer(*NLI[scorer_name], device)
        scores = sc.score([(ctx, hypothesis(desc, v)) for ctx, desc, v in items])
        name = scorer_name
    dest = OUT / f"cuad_verify_{name}_{split}.jsonl"
    with dest.open("w") as out:
        for (did, slot, f, s, e, v), x in zip(keys, scores):
            out.write(json.dumps({"doc_id": did, "slot": slot, "field": f, "start": s, "end": e, "text": v,
                                  "score": round(float(x), 5)}, ensure_ascii=False) + "\n")
    print(f"{dest.name}: {len(items)} pairs in {time.perf_counter() - t0:.0f}s ({sc.params} params)")


# ---------- training on cuad_train ----------
def overlap_ok(s, e, gold):
    for g in gold:
        inter = min(e, g["end"]) - max(s, g["start"])
        if inter > 0 and (e - s) - inter <= 0.5 * (e - s):
            return True
    return False


def train(out_dir, epochs=2, lr=3e-5, bs=16, seed=0):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    rng = random.Random(seed)
    torch.manual_seed(seed)
    docs = load("cuad_train")
    ex = []
    for d in docs.values():
        text = d["text"]
        for s, e, v in candidates(text):
            ctx = context(text, s, e)
            for f in FIELDS:
                y = int(d["fields"][f]["status"] == "present" and overlap_ok(s, e, d["fields"][f]["values"]))
                for desc in rng.sample(TRAIN_DESC[f], 2):
                    ex.append((desc, ctx, y))
    print(f"examples {len(ex)} positive {sum(y for *_, y in ex)}", flush=True)
    repo, rev = NLI["nli-small"]
    path = local_snapshot(repo, rev)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=2, ignore_mismatched_sizes=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(ex) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / max(1, int(0.06 * steps))) * max(0.0, (steps - s) / steps))
    t0, step = time.perf_counter(), 0
    for epoch in range(epochs):
        rng.shuffle(ex)
        for i in range(0, len(ex), bs):
            b = ex[i:i + bs]
            enc = tok([x for x, _, _ in b], [c for _, c, _ in b], truncation="only_second", max_length=256,
                      padding=True, return_tensors="pt").to(device)
            loss = torch.nn.functional.cross_entropy(model(**enc).logits, torch.tensor([y for *_, y in b], device=device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            if step % 200 == 0:
                print(f"epoch {epoch} step {step}/{steps} loss {loss.item():.4f} {time.perf_counter() - t0:.0f}s", flush=True)
    out = HERE / out_dir
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "train_meta.json").write_text(json.dumps({"base": repo, "base_revision": rev, "data": "cuad_train", "examples": len(ex),
        "positives": sum(y for *_, y in ex), "epochs": epochs, "lr": lr, "batch_size": bs, "seed": seed, "device": device,
        "train_seconds": round(time.perf_counter() - t0), "context_chars": CTX, "train_descriptions": TRAIN_DESC}, indent=2) + "\n")
    print("saved", out)


# ---------- systems and scoring ----------
def top_preds(rows):
    """{(doc, slot, field): (score, start, end, text)} best-scoring span; ties -> earliest."""
    best = {}
    for r in rows:
        k = (r["doc_id"], r["slot"], r["field"])
        cand = (r["score"], -r["start"], r)
        if k not in best or cand[:2] > best[k][:2]:
            best[k] = cand
    return {k: v[2] for k, v in best.items()}


def system_preds(system, split):
    docs = load(split)
    if system == "rules":
        out = {}
        for did, d in docs.items():
            text, cs = d["text"], candidates(d["text"])
            eff = [c for c in cs if "effective" in text[max(0, c[0] - 80):c[0]].lower()]
            for slot in SLOTS:
                if cs:
                    out[(did, slot, "agreement_date")] = {"start": cs[0][0], "end": cs[0][1], "text": cs[0][2], "score": 1.0}
                if eff:
                    out[(did, slot, "effective_date")] = {"start": eff[0][0], "end": eff[0][1], "text": eff[0][2], "score": 1.0}
        return out
    if system in ("gliner", "gliformer"):
        rows = []
        for l in (OUT / f"cuad_{system}_{split}.jsonl").read_text().splitlines():
            r = json.loads(l)
            rows += [dict(sp, doc_id=r["doc_id"], slot=r["slot"]) for sp in r["spans"]]
        return top_preds(rows)
    rows = [json.loads(l) for l in (OUT / f"cuad_verify_{system}_{split}.jsonl").read_text().splitlines()]
    return top_preds(rows)


def evaluate(preds, split, t, boot=0, seed=0, slots=SLOTS):
    docs = load(split)
    outs = []
    for did, d in docs.items():
        for slot in slots:
            for f in FIELDS:
                g = d["fields"][f]
                p = preds.get((did, slot, f))
                if p is not None and p["score"] < t:
                    p = None
                outs.append({"doc": did, "slot": slot, "field": f, "present": g["status"] == "present", "pred": p is not None,
                             "ok": p is not None and g["status"] == "present" and overlap_ok(p["start"], p["end"], g["values"]),
                             "strict": p is not None and any((p["start"], p["end"]) == (v["start"], v["end"]) for v in g["values"])})

    def summ(os_):
        pres = [o for o in os_ if o["present"]]
        ab = [o for o in os_ if not o["present"]]
        npred = sum(o["pred"] for o in os_)
        tp = sum(o["ok"] for o in pres)
        P = tp / npred if npred else 0.0
        R = tp / len(pres) if pres else 0.0
        return {"recall": R, "strict_recall": sum(o["strict"] for o in pres) / max(1, len(pres)), "precision": P,
                "f1": 2 * P * R / (P + R) if P + R else 0.0, "absent_fp": sum(o["pred"] for o in ab), "absent": len(ab),
                "fp_rate": sum(o["pred"] for o in ab) / len(ab) if ab else 0.0, "present": len(pres), "correct": tp}

    s = summ(outs)
    per_slot = {sl: summ([o for o in outs if o["slot"] == sl]) for sl in slots}
    s["worst_slot"] = min(slots, key=lambda sl: per_slot[sl]["recall"])
    s["worst_slot_recall"] = per_slot[s["worst_slot"]]["recall"]
    s["worst_slot_f1"] = min(v["f1"] for v in per_slot.values())
    s["per_field"] = {f: summ([o for o in outs if o["field"] == f]) for f in FIELDS}
    idx = {(o["doc"], o["slot"], o["field"]): o for o in outs}
    both = [idx[(did, sl, "agreement_date")]["ok"] and idx[(did, sl, "effective_date")]["ok"]
            for did, d in docs.items() for sl in slots
            if all(d["fields"][f]["status"] == "present" for f in FIELDS)]
    s["both_right"], s["both_n"] = sum(both), len(both)
    if boot:
        rng = random.Random(seed)
        ids = sorted(docs)
        by = defaultdict(list)
        for o in outs:
            by[o["doc"]].append(o)
        samp = defaultdict(list)
        for _ in range(boot):
            b = summ([o for i in (rng.choice(ids) for _ in ids) for o in by[i]])
            for k in ("recall", "fp_rate", "f1"):
                samp[k].append(b[k])
        s["ci95"] = {k: (sorted(v)[int(0.025 * boot)], sorted(v)[int(0.975 * boot) - 1]) for k, v in samp.items()}
    return s


def run_eval(systems):
    res = {"_note": "measured locally; CUAD v1 official test split (102 contracts); thresholds chosen on cuad_cal",
           "points": {}, "cuad_cal": {}, "cuad_test": {}}
    for system in systems:
        try:
            cal = system_preds(system, "cuad_cal")
            test = system_preds(system, "cuad_test")
        except FileNotFoundError as e:
            print("missing", system, e.filename)
            continue
        grid = [1.0] if system == "rules" else GRID
        rows = [(t, evaluate(cal, "cuad_cal", t)) for t in grid]
        ok = [(t, s) for t, s in rows if s["worst_slot_recall"] >= FLOOR]
        t, s = max(ok, key=lambda x: x[0]) if ok else max(rows, key=lambda x: (x[1]["worst_slot_f1"], x[0]))
        res["points"][system] = {"threshold": t, "floor_met": bool(ok)}
        res["cuad_cal"][system] = s
        ts = evaluate(test, "cuad_test", t, boot=1000)
        res["cuad_test"][system] = ts
        ci = ts["ci95"]
        pf = ts["per_field"]
        print(f"{system:18s} t={t:<5} floor={'Y' if ok else 'n'} | cal R {s['recall']:.3f} FP {s['fp_rate']:.3f} | "
              f"TEST R {ts['recall']:.3f} [{ci['recall'][0]:.2f},{ci['recall'][1]:.2f}] strictR {ts['strict_recall']:.3f} "
              f"worst {ts['worst_slot_recall']:.3f}({ts['worst_slot']}) FP {ts['absent_fp']}/{ts['absent']}={ts['fp_rate']:.3f} "
              f"F1 {ts['f1']:.3f} both {ts['both_right']}/{ts['both_n']} | agr R{pf['agreement_date']['recall']:.2f} FP{pf['agreement_date']['fp_rate']:.2f} "
              f"eff R{pf['effective_date']['recall']:.2f} FP{pf['effective_date']['fp_rate']:.2f}", flush=True)
        # secondary operating point (also chosen on cuad_cal): lowest threshold with absent FP <= 0.10
        if system != "rules":
            low = [(t2, s2) for t2, s2 in rows if s2["fp_rate"] <= 0.10]
            if low:
                t2, s2 = min(low, key=lambda x: x[0])
                ts2 = evaluate(test, "cuad_test", t2, boot=1000)
                res.setdefault("fp10", {})[system] = {"threshold": t2, "cal": s2, "test": ts2}
                pf2 = ts2["per_field"]
                print(f"{'':18s} fp10 t={t2:<5} | cal R {s2['recall']:.3f} FP {s2['fp_rate']:.3f} | TEST R {ts2['recall']:.3f} "
                      f"FP {ts2['absent_fp']}/{ts2['absent']}={ts2['fp_rate']:.3f} F1 {ts2['f1']:.3f} both {ts2['both_right']}/{ts2['both_n']} | "
                      f"agr R{pf2['agreement_date']['recall']:.2f} FP{pf2['agreement_date']['fp_rate']:.2f} "
                      f"eff R{pf2['effective_date']['recall']:.2f} FP{pf2['effective_date']['fp_rate']:.2f}", flush=True)
            else:
                print(f"{'':18s} fp10: no threshold reaches absent FP <= 0.10 on cuad_cal")
    (OUT / "cuad_results.json").write_text(json.dumps(res, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gliner", "verify", "train", "eval"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.cmd == "gliner":
        run_gliner(a.args[0])
    elif a.cmd == "verify":
        run_verify(a.args[0], a.args[1], a.tag)
    elif a.cmd == "train":
        train(a.args[0] if a.args else "models/verifier-cuad")
    else:
        run_eval(a.args or ["rules", "gliner", "nli-base", "decide", "trained-offer", "trained-cuad"])


if __name__ == "__main__":
    main()
