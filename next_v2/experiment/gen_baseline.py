"""Fine-tuned small generative baseline (paper TODO): does fine-tuning alone, without the cross-encoder
architecture, give the 142M verifier's selectivity?

Same supervision as train_verifier.py: the train split (generator G1, 960 letters) and the training
descriptions in pools/train_descriptions.json (disjoint from the evaluation descriptions d0-d6).
One example per (letter, field) with one training description drawn at random:

    Document:\n<letter>\n\nField: <description>\nAnswer:  ->  " <value> ||| <quote>" or " null"

The quote is about 12 words around the gold occurrence; at test time llm_baseline.locate() turns
(value, quote) into a span, exactly as in the LLM extract role. Loss is on the answer tokens only.

Score for threshold sweeps: 1 - P(" null") at the first answer token. When greedy decoding answers
null, a value is still decoded with " null" banned at that step, so every query has a candidate with
a score below 0.5 and thresholds can be swept on calibration like every other system. "As returned"
predictions are those with score >= 0.5 (greedy did not answer null).

Outputs (verify.py cache format, so systems.scored_preds("verify:gen_qwen3-0.6b_<split>") reads them):
    outputs/gen_qwen3-0.6b_{calibration,test,dev}.jsonl
    outputs/gen_train_log.jsonl            per-step loss with timestamps (dashboard panel)
    models/gen-qwen3-0.6b/                  fine-tuned weights (git-ignored)

    ~/.venvs/nlu-regex/bin/python gen_baseline.py train [--limit 200 --epochs 1]
    ~/.venvs/nlu-regex/bin/python gen_baseline.py predict calibration   (also test, dev)
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
sys.path.insert(0, str(HERE))
from llm_baseline import locate  # noqa: E402
from verify import FIELDS, SLOTS, SPEC, load_docs  # noqa: E402

BASE, REV = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"
MODEL_DIR = HERE / "models" / "gen-qwen3-0.6b"
LOG = OUT / "gen_train_log.jsonl"
SEP = " ||| "


def prompt(text, desc):
    return f"Document:\n{text}\n\nField: {desc}\nAnswer:"


def quote_around(text, s, e, left=60, right=30):
    lo, hi = max(0, s - left), min(len(text), e + right)
    while 0 < lo < s and not text[lo - 1].isspace():
        lo += 1
    while e < hi < len(text) and not text[hi].isspace():
        hi -= 1
    return " ".join(text[lo:hi].split())


def target(doc, f):
    x = doc["fields"][f]
    if x["status"] != "present" or not x["values"]:
        return " null"
    v = x["values"][0]
    return f" {v['text']}{SEP}{quote_around(doc['text'], v['start'], v['end'])}"


def train_examples(rng, limit=0):
    docs = [json.loads(l) for l in (HERE / "data" / "train.jsonl").read_text().splitlines() if l.strip()]
    tdesc = {k: v for k, v in json.loads((HERE / "pools" / "train_descriptions.json").read_text()).items() if not k.startswith("_")}
    ex = [(prompt(d["text"], rng.choice(tdesc[f])), target(d, f)) for d in docs for f in FIELDS]
    rng.shuffle(ex)
    return ex[:limit] if limit else ex


def device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_base():
    from huggingface_hub import snapshot_download
    path = snapshot_download(BASE, revision=REV)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    return tok, model


def train(args):
    rng = random.Random(0)
    torch.manual_seed(0)
    tok, model = load_base()
    dev = device()
    model.to(dev).train()
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    ex = train_examples(rng, args.limit)
    enc = []
    for p, t in ex:
        pi = tok(p, add_special_tokens=False)["input_ids"]
        ti = tok(t, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        enc.append((pi + ti, [-100] * len(pi) + ti))
    # length-bucketed batches keep padding low
    order = sorted(range(len(enc)), key=lambda i: len(enc[i][0]))
    if args.longest:  # memory check: only the longest examples
        order = order[-args.longest:]
    batches = [order[i:i + args.batch] for i in range(0, len(order), args.batch)]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    steps = args.epochs * math.ceil(len(batches) / args.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * max(0.0, 1 - s / steps))
    LOG.write_text("")
    t0, step, micro = time.perf_counter(), 0, 0
    for ep in range(args.epochs):
        rng.shuffle(batches)
        for bi, b in enumerate(batches):
            L = max(len(enc[i][0]) for i in b)
            ids = torch.full((len(b), L), tok.pad_token_id or tok.eos_token_id)
            lab = torch.full((len(b), L), -100)
            att = torch.zeros((len(b), L), dtype=torch.long)
            for r, i in enumerate(b):
                x, y = enc[i]
                ids[r, :len(x)], lab[r, :len(y)], att[r, :len(x)] = torch.tensor(x), torch.tensor(y), 1
            with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=dev == "mps"):
                # logits only where there is a label (answer tokens): full-vocabulary logits for every
                # letter token would need several GB per batch
                hid = model.model(input_ids=ids.to(dev), attention_mask=att.to(dev)).last_hidden_state
                y = lab[:, 1:].to(dev)
                keep = y != -100
                logits = model.lm_head(hid[:, :-1][keep])
            loss = torch.nn.functional.cross_entropy(logits.float(), y[keep])
            (loss / args.accum).backward()
            del hid, logits
            micro += 1
            if micro % args.accum and bi != len(batches) - 1:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(), sched.step(), opt.zero_grad(set_to_none=True)
            if dev == "mps":
                torch.mps.empty_cache()
            step += 1
            if step % 10 == 0 or step == steps:
                with LOG.open("a") as f:
                    f.write(json.dumps({"ts": round(time.time(), 1), "step": step, "steps": steps, "epoch": ep,
                                        "loss": round(loss.item(), 4), "lr": sched.get_last_lr()[0],
                                        "elapsed": round(time.perf_counter() - t0, 1)}) + "\n")
                print(f"step {step}/{steps} loss {loss.item():.4f} {time.perf_counter() - t0:.0f}s", flush=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(MODEL_DIR)
    tok.save_pretrained(MODEL_DIR)
    (MODEL_DIR / "train_meta.json").write_text(json.dumps({
        "base": BASE, "revision": REV, "examples": len(enc), "epochs": args.epochs, "batch": args.batch, "accum": args.accum, "lr": args.lr,
        "train_seconds": round(time.perf_counter() - t0), "device": dev, "precision": "fp32 weights, bf16 autocast",
        "format": "Document/Field/Answer; target ' value ||| quote' or ' null'; loss on answer tokens"}, indent=2) + "\n")


@torch.inference_mode()
def predict(args):
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    tok.padding_side = "left"
    dev = device()
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16).to(dev).eval()
    null_id = tok(" null", add_special_tokens=False)["input_ids"]
    assert len(null_id) == 1, null_id
    null_id = null_id[0]
    docs = load_docs(args.split)
    slots = ["d1"] if args.split in ("dev", "edgar") else SLOTS
    queries = [(did, sl, f) for did in sorted(docs)[: args.limit or None] for sl in slots for f in FIELDS
               if SPEC["fields"][f]["descriptions"][sl]["text"]]
    dest = OUT / f"gen_qwen3-0.6b_{args.split}.jsonl"
    done = set()
    if dest.exists():
        done = {(r["doc_id"], r["slot"], r["field"]) for r in map(json.loads, dest.read_text().splitlines())}
    todo = [q for q in queries if q not in done]
    print(f"{dest.name}: {len(todo)} queries ({len(done)} cached)", flush=True)
    t0 = time.perf_counter()

    def run(batch, ban):
        ps = [prompt(docs[d]["text"], SPEC["fields"][f]["descriptions"][sl]["text"]) for d, sl, f in batch]
        enc = tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        kw = {"bad_words_ids": [[null_id]]} if ban else {}
        g = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False, output_scores=True,
                           return_dict_in_generate=True, pad_token_id=tok.pad_token_id or tok.eos_token_id, **kw)
        p_null = torch.softmax(g.scores[0].float(), -1)[:, null_id].tolist() if not ban else None
        outs = tok.batch_decode(g.sequences[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return outs, p_null

    with dest.open("a") as out:
        for i in range(0, len(todo), args.batch):
            batch = todo[i:i + args.batch]
            outs, p_null = run(batch, False)
            # first-token p_null comes from the unbanned pass; the banned pass is only for a fallback value
            redo = [j for j, o in enumerate(outs) if o.strip().split("\n")[0].split(SEP.strip())[0].strip().lower() in ("null", "")]
            if redo:
                outs2, _ = run([batch[j] for j in redo], True)
                for j, o in zip(redo, outs2):
                    outs[j] = o
            for (did, sl, f), o, pn in zip(batch, outs, p_null):
                text = docs[did]["text"]
                o = o.strip().split("\n")[0]  # the answer is one line; anything after it is ignored
                val, _, quote = o.partition(SEP.strip())
                val, quote = val.strip(), quote.strip()
                sp = locate(text, val, quote) if val and val.lower() != "null" else None
                row = {"doc_id": did, "slot": sl, "field": f, "raw": o.strip()[:300], "score": round(1 - pn, 5)}
                if sp:
                    row.update(start=sp[0], end=sp[1], text=text[sp[0]:sp[1]])
                else:  # unlocatable value: counts as a wrong answer if accepted
                    row.update(start=-1, end=-1, text=val)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            n = i + len(batch)
            if (i // args.batch) % 10 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} {time.perf_counter() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--limit", type=int, default=0)
    t.add_argument("--epochs", type=int, default=1)
    t.add_argument("--batch", type=int, default=4)
    t.add_argument("--accum", type=int, default=2)
    t.add_argument("--longest", type=int, default=0)
    t.add_argument("--lr", type=float, default=1e-5)
    p = sub.add_parser("predict")
    p.add_argument("split", choices=["calibration", "test", "dev", "edgar"])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--max-new", type=int, default=48)
    args = ap.parse_args()
    {"train": train, "predict": predict}[args.cmd](args)


if __name__ == "__main__":
    main()
