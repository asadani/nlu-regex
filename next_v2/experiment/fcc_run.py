"""P3: look-alike role extraction on RealKIE FCC invoices (see fcc_prep.py).

    P=~/.venvs/nlu-regex/bin/python
    $P fcc_run.py gliner fcc_cal ; $P fcc_run.py gliner fcc_test
    $P fcc_run.py train                                   # verifier fine-tuned on fcc_train
    $P fcc_run.py verify trained:models/verifier-fcc fcc_cal --tag=-fcc     (and fcc_test)
    $P fcc_run.py verify trained:models/verifier-small fcc_test --tag=-offer  (zero-shot transfer)
    $P fcc_run.py eval

Match rule: a prediction is correct if it overlaps a labelled span of the field with at most half
of its characters outside it, or if its normalised text equals a labelled value (RealKIE does
not label every repeated mention). Thresholds are chosen on fcc_cal (RealKIE "val") with the
same floor rule as before and frozen before fcc_test is scored. Descriptions below were fixed
before any scoring.
"""
import argparse
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import torch

from fcc_prep import FIELDS, FTYPE, candidates, overlap_ok
from verify import CTX, NLI, TrainedScorer, context, local_snapshot

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
DESC = {
    "advertiser": {"d0": "advertiser",
                   "d1": "The political campaign, committee or organisation whose advertisement the station aired",
                   "d2": "Name of the client on whose behalf the airtime was bought."},
    "agency": {"d0": "agency",
               "d1": "The advertising or media-buying agency that placed the order with the station",
               "d2": "The intermediary firm that bought the airtime for the advertiser and earns a commission."},
    "gross_total": {"d0": "gross total",
                    "d1": "The total invoice amount before the agency commission is deducted",
                    "d2": "Sum of all charges on the invoice, prior to any commission."},
    "net_amount_due": {"d0": "net amount due",
                       "d1": "The amount payable after the agency commission is deducted",
                       "d2": "What the payer actually owes the station once commission is subtracted."},
    "agency_commission": {"d0": "agency commission",
                          "d1": "The commission amount deducted for the agency",
                          "d2": "The fee the agency keeps, taken off the gross amount."},
}
SLOTS = ["d0", "d1", "d2"]
TRAIN_DESC = {
    "advertiser": ["client name", "Who is the ad for?", "the sponsor of the commercials", "campaign or product being advertised"],
    "agency": ["media buyer", "Which agency booked this?", "the buying agency on the order", "firm acting as agent for the client"],
    "gross_total": ["total gross amount", "What is the invoice total before deductions?", "gross invoice value", "full amount of the order"],
    "net_amount_due": ["net total", "How much must be paid?", "balance due after commission", "net payable to the station"],
    "agency_commission": ["commission", "How much commission does the agency get?", "agency discount amount", "commission deducted"],
}
FLOOR = 0.90
GRID = [round(x / 100, 2) for x in range(1, 100)] + [0.995, 0.999]
NEG_PER_FIELD = 24  # negatives sampled per document and field for training (half are look-alike gold)


def load(split):
    return {d["doc_id"]: d for d in (json.loads(l) for l in (HERE / "data" / f"{split}.jsonl").read_text().split("\n") if l.strip())}


def norm(v):
    v = re.sub(r"\s+", " ", v).strip().lower()
    return v.strip("$() ,.;")


def correct(s, e, v, gold):
    return overlap_ok(s, e, gold) or norm(v) in {norm(g["text"]) for g in gold}


# ---------- engines ----------
def run_gliner(split):
    from gliner2 import AutoExtractor
    from run_engines import CHECKPOINTS, windows
    docs = load(split)
    torch.set_num_threads(4)
    model = AutoExtractor.from_pretrained(local_snapshot(*CHECKPOINTS["gliner"])).to("cpu").eval()
    dest = OUT / f"fcc_gliner_{split}.jsonl"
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
    print(f"{dest.name}: {len(docs)} invoices in {time.perf_counter() - t0:.0f}s")


def run_verify(scorer_name, split, tag):
    docs = load(split)
    keys, items = [], []
    for did, d in docs.items():
        text = d["text"]
        for t in ("org", "money"):
            for s, e, v in candidates(text, t):
                ctx = context(text, s, e)
                for f in FIELDS:
                    if FTYPE[f] != t:
                        continue
                    for slot in SLOTS:
                        keys.append((did, slot, f, s, e, v))
                        items.append((DESC[f][slot], ctx))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    sc = TrainedScorer(scorer_name.split(":", 1)[1], device)
    t0 = time.perf_counter()
    scores = sc.score(items)
    dest = OUT / f"fcc_verify_trained{tag}_{split}.jsonl"
    with dest.open("w") as out:
        for (did, slot, f, s, e, v), x in zip(keys, scores):
            out.write(json.dumps({"doc_id": did, "slot": slot, "field": f, "start": s, "end": e, "text": v,
                                  "score": round(float(x), 5)}, ensure_ascii=False) + "\n")
    print(f"{dest.name}: {len(items)} pairs in {time.perf_counter() - t0:.0f}s ({sc.params} params)")


def train(out_dir, epochs=2, lr=3e-5, bs=16, seed=0):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    rng = random.Random(seed)
    torch.manual_seed(seed)
    docs = load("fcc_train")
    ex = []
    for d in docs.values():
        text = d["text"]
        cands = {t: candidates(text, t) for t in ("org", "money")}
        for f in FIELDS:
            g = d["fields"][f]
            pos, hard, easy = [], [], []
            looks = [o for o in FIELDS if o != f and FTYPE[o] == FTYPE[f]]
            for s, e, v in cands[FTYPE[f]]:
                if g["status"] == "present" and correct(s, e, v, g["values"]):
                    pos.append((s, e))
                elif any(d["fields"][o]["status"] == "present" and correct(s, e, v, d["fields"][o]["values"]) for o in looks):
                    hard.append((s, e))
                else:
                    easy.append((s, e))
            negs = rng.sample(hard, min(len(hard), NEG_PER_FIELD // 2))
            negs += rng.sample(easy, min(len(easy), NEG_PER_FIELD - len(negs)))
            for (s, e), y in [(p, 1) for p in pos] + [(n, 0) for n in negs]:
                ctx = context(text, s, e)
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
    (out / "train_meta.json").write_text(json.dumps({"base": repo, "base_revision": rev, "data": "fcc_train (RealKIE train)",
        "examples": len(ex), "positives": sum(y for *_, y in ex), "neg_per_field": NEG_PER_FIELD, "epochs": epochs, "lr": lr,
        "batch_size": bs, "seed": seed, "device": device, "train_seconds": round(time.perf_counter() - t0),
        "context_chars": CTX, "train_descriptions": TRAIN_DESC}, indent=2) + "\n")
    print("saved", out)


# ---------- systems and scoring ----------
def top_preds(rows):
    best = {}
    for r in rows:
        k = (r["doc_id"], r["slot"], r["field"])
        cand = (r["score"], -r["start"], r)
        if k not in best or cand[:2] > best[k][:2]:
            best[k] = cand
    return {k: v[2] for k, v in best.items()}


KEYWORDS = {"advertiser": r"advertiser", "agency": r"agency(?!\s*comm)", "gross_total": r"gross",
            "net_amount_due": r"net\b", "agency_commission": r"commission"}


def system_preds(system, split):
    docs = load(split)
    if system == "rules":  # first candidate of the right type within 80 chars after the field's keyword
        out = {}
        for did, d in docs.items():
            text = d["text"]
            cands = {t: candidates(text, t) for t in ("org", "money")}
            for f in FIELDS:
                hit = None
                for m in re.finditer(KEYWORDS[f], text, flags=re.I):
                    nxt = [c for c in cands[FTYPE[f]] if m.end() <= c[0] <= m.end() + 80
                           and not re.search(KEYWORDS[f], c[2], flags=re.I)]
                    if nxt:
                        hit = nxt[0]
                        break
                if hit:
                    for slot in SLOTS:
                        out[(did, slot, f)] = {"start": hit[0], "end": hit[1], "text": hit[2], "score": 1.0}
        return out
    if system in ("gliner", "gliformer"):
        rows = []
        for l in (OUT / f"fcc_{system}_{split}.jsonl").read_text().splitlines():
            r = json.loads(l)
            rows += [dict(sp, doc_id=r["doc_id"], slot=r["slot"]) for sp in r["spans"]]
        return top_preds(rows)
    rows = [json.loads(l) for l in (OUT / f"fcc_verify_{system}_{split}.jsonl").read_text().splitlines()]
    return top_preds(rows)


# Label audit of fcc_test (hand check 2026-12-01): 538a2870 has no labels at all although it names an
# advertiser and an agency; in each of the other 5 advertiser-"absent" invoices an unlabelled
# advertiser/agency-like name is printed (bill-to line, campaign name, "Bill Address"). With audit=True
# the unlabelled invoice is dropped and advertiser-absent outcomes are not scored.
AUDIT_DROP = {"538a2870"}
AUDIT_SKIP_ABSENT = {"advertiser"}
# Audit v2 (2026-12-04, outputs/fcc_label_audit.json): in these 13 agency-"absent" test invoices an agency
# is printed in the slot that is labelled Agency on other invoices of the same template (billing-address
# party, "In Account With" party, contract "And:" party). With audit="v2", those agency queries are also
# not scored. The remaining 8 agency-absent test queries are scored.
AUDIT2_AGENCY_GAPS = {"0c371eff", "12c9a2ef", "2da34ee2", "afca435e", "d2ccb81a", "ef0a30c8",  # template rules
                      "409dc90c", "50e857bb", "53a6c47c", "69585c00", "a9ab7db7", "e49adeaf", "f96cdd90"}  # read by hand


def evaluate(preds, split, t, boot=0, seed=0, slots=SLOTS, audit=False):
    docs = load(split)
    if audit:
        docs = {k: v for k, v in docs.items() if k[:8] not in AUDIT_DROP}
    outs = []
    for did, d in docs.items():
        for slot in slots:
            for f in FIELDS:
                g = d["fields"][f]
                if audit and f in AUDIT_SKIP_ABSENT and g["status"] == "absent":
                    continue
                if audit == "v2" and f == "agency" and g["status"] == "absent" and did[:8] in AUDIT2_AGENCY_GAPS:
                    continue
                p = preds.get((did, slot, f))
                if p is not None and p["score"] < t:
                    p = None
                ok = p is not None and g["status"] == "present" and p["start"] >= 0 and correct(p["start"], p["end"], p["text"], g["values"])
                if p is not None and p["start"] < 0 and g["status"] == "present":  # unlocated LLM value: text match only
                    ok = norm(p["text"]) in {norm(v["text"]) for v in g["values"]}
                outs.append({"doc": did, "slot": slot, "field": f, "present": g["status"] == "present", "pred": p is not None, "ok": ok})

    def summ(os_):
        pres = [o for o in os_ if o["present"]]
        ab = [o for o in os_ if not o["present"]]
        npred = sum(o["pred"] for o in os_)
        tp = sum(o["ok"] for o in pres)
        P = tp / npred if npred else 0.0
        R = tp / len(pres) if pres else 0.0
        return {"recall": R, "precision": P, "f1": 2 * P * R / (P + R) if P + R else 0.0,
                "absent_fp": sum(o["pred"] for o in ab), "absent": len(ab),
                "fp_rate": sum(o["pred"] for o in ab) / len(ab) if ab else 0.0, "present": len(pres), "correct": tp}

    s = summ(outs)
    per_slot = {sl: summ([o for o in outs if o["slot"] == sl]) for sl in slots}
    s["worst_slot"] = min(slots, key=lambda sl: per_slot[sl]["recall"])
    s["worst_slot_recall"] = per_slot[s["worst_slot"]]["recall"]
    s["worst_slot_f1"] = min(v["f1"] for v in per_slot.values())
    s["per_field"] = {f: summ([o for o in outs if o["field"] == f]) for f in FIELDS}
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


def fmt(ts):
    pf = ts["per_field"]
    return (f"R {ts['recall']:.3f} worst {ts['worst_slot_recall']:.3f}({ts['worst_slot']}) FP {ts['absent_fp']}/{ts['absent']}="
            f"{ts['fp_rate']:.3f} F1 {ts['f1']:.3f} | " + " ".join(f"{f[:6]} R{pf[f]['recall']:.2f}/FP{pf[f]['fp_rate']:.2f}" for f in FIELDS))


def run_eval(systems):
    res = {"_note": "measured locally; RealKIE fcc_invoices official test (74 invoices); thresholds chosen on fcc_cal (RealKIE val)",
           "points": {}, "fcc_cal": {}, "fcc_test": {}, "fp10": {}}
    for system in systems:
        try:
            cal = system_preds(system, "fcc_cal")
            test = system_preds(system, "fcc_test")
        except FileNotFoundError as e:
            print("missing", system, e.filename)
            continue
        grid = [1.0] if system == "rules" else GRID
        rows = [(t, evaluate(cal, "fcc_cal", t)) for t in grid]
        ok = [(t, s) for t, s in rows if s["worst_slot_recall"] >= FLOOR]
        t, s = max(ok, key=lambda x: x[0]) if ok else max(rows, key=lambda x: (x[1]["worst_slot_f1"], x[0]))
        res["points"][system] = {"threshold": t, "floor_met": bool(ok)}
        res["fcc_cal"][system] = s
        ts = evaluate(test, "fcc_test", t, boot=1000)
        res["fcc_test"][system] = ts
        ci = ts["ci95"]
        print(f"{system:16s} t={t:<5} | cal R {s['recall']:.3f} FP {s['fp_rate']:.3f} | TEST {fmt(ts)} "
              f"[R {ci['recall'][0]:.2f}-{ci['recall'][1]:.2f}, F1 {ci['f1'][0]:.2f}-{ci['f1'][1]:.2f}]", flush=True)
        if system != "rules":
            low = [(t2, s2) for t2, s2 in rows if s2["fp_rate"] <= 0.10]
            if low:
                t2, s2 = min(low, key=lambda x: x[0])
                ts2 = evaluate(test, "fcc_test", t2, boot=1000)
                res["fp10"][system] = {"threshold": t2, "cal": s2, "test": ts2}
                print(f"{'':16s} fp10 t={t2:<5} | TEST {fmt(ts2)}", flush=True)
    (OUT / "fcc_results.json").write_text(json.dumps(res, indent=2) + "\n")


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
        train(a.args[0] if a.args else "models/verifier-fcc")
    else:
        run_eval(a.args or ["rules", "gliner", "trained-offer", "trained-fcc"])


if __name__ == "__main__":
    main()
