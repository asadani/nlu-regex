"""Run frozen extractors on a split and cache every returned span with its score.

Engines:
    gliner   GLiNER2.5-base, one call per window with all 13 fields (key -> description)
    calon    CalOn 0.6B, same schema and windows
    typed    GLiNER2.5-base with five generic types (candidate proposer, description-free)

Every engine sees identical paragraph-aligned windows of at most --window words, so the
CalOn 1,024-token limit is never exceeded. Spans are cached at a low threshold so operating
points can be swept offline. Run from next_v2/experiment with the project venv:

    ~/.venvs/nlu-regex/bin/python run_engines.py gliner calibration
"""
import argparse
import hashlib
import json
import os
import platform
import time
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import torch
from huggingface_hub import snapshot_download
from torch.nn.attention import SDPBackend, sdpa_kernel

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE.parent / "annotation" / "fields.json").read_text())
FIELDS = list(SPEC["fields"])
SLOTS = ["d0", "d1", "d2", "d3", "d4", "d5", "d6"]
CHECKPOINTS = {"gliner": ("fastino/gliner2.5-base-v1", "07d99c0ba5d15cb3b24e0a236fa99bdd4ef87a5c"),
               "calon": ("calon-ai/calon-0.6b", "7b7397e1dbb7466f8377d4f4316f3e6f0b6430ad")}
TYPES = {"organisation": "name of a company, firm or organisation",
         "person": "full name of a person",
         "date": "a calendar date",
         "amount": "an amount of money with its currency",
         "location": "a city or office location"}
LOW = 0.05


def windows(text, max_words):
    """Greedy paragraph-aligned windows: (start_offset, chunk). A paragraph longer than the
    limit becomes its own window."""
    paras, pos = [], 0
    for block in text.split("\n\n"):
        start = text.index(block, pos)
        paras.append((start, start + len(block)))
        pos = start + len(block)
    out, cur = [], None
    for s, e in paras:
        w = len(text[s:e].split())
        if cur and cur[2] + w <= max_words:
            cur = (cur[0], e, cur[2] + w)
        else:
            if cur:
                out.append(cur)
            cur = (s, e, w)
    out.append(cur)
    return [(s, text[s:e]) for s, e, _ in out]


def descriptions(slot, keys):
    out = {}
    for i, name in enumerate(FIELDS):
        desc = SPEC["fields"][name]["descriptions"][slot]["text"]
        key = name if keys == "named" else f"field_{i + 1:02d}"
        out[key] = (name, desc)
    return out


def cpu_kernel(backends, *args, **kwargs):
    if backends == [SDPBackend.EFFICIENT_ATTENTION]:
        backends = [SDPBackend.MATH]
    return sdpa_kernel(backends, *args, **kwargs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine", choices=["gliner", "calon", "typed"])
    ap.add_argument("split")
    ap.add_argument("--keys", choices=["named", "neutral"], default="named")
    ap.add_argument("--window", type=int, default=300)
    ap.add_argument("--slots", nargs="*", default=SLOTS)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    data_path = HERE / "data" / f"{args.split}.jsonl"
    if args.split == "dev":
        data_path = HERE.parent / "annotation" / "data" / "dev_pilot.jsonl"
    raw = data_path.read_bytes()
    docs = [json.loads(l) for l in raw.decode().splitlines() if l.strip()][:args.limit]
    torch.set_num_threads(4)
    repo, rev = CHECKPOINTS["calon" if args.engine == "calon" else "gliner"]
    t0 = time.perf_counter()
    path = snapshot_download(repo, revision=rev)
    if args.engine == "calon":
        from calon.model.pipeline import CalOn
        model = CalOn.from_pretrained(path, device="cpu")
        module = model.model
    else:
        from gliner2 import AutoExtractor
        model = AutoExtractor.from_pretrained(path).to("cpu").eval()
        module = model
    load = time.perf_counter() - t0
    name = f"{args.engine}{('_' + args.keys) if args.engine != 'typed' else ''}{args.tag}_{args.split}"
    dest = HERE / "outputs" / f"{name}.jsonl"
    tmp = dest.with_suffix(".tmp")
    slots = ["types"] if args.engine == "typed" else args.slots
    with torch.inference_mode(), tmp.open("w") as out:
        for doc in docs:
            text = doc["text"]
            wins = windows(text, args.window)
            for slot in slots:
                if args.engine == "typed":
                    schema = {k: (k, v) for k, v in TYPES.items()}
                else:
                    schema = descriptions(slot, args.keys)
                types = {k: d for k, (_, d) in schema.items()}
                spans = []
                tic = time.perf_counter()
                for off, chunk in wins:
                    if args.engine == "calon":
                        with patch("torch.nn.attention.sdpa_kernel", cpu_kernel):
                            res = model.extract_entities(chunk, types, threshold=LOW)
                        items = [(r["label"], r["start"], r["end"], r["score"]) for r in res]
                    else:
                        res = model.extract_entities(chunk, types, threshold=LOW, include_spans=True,
                                                     include_confidence=True)
                        items = [(lab, r["start"], r["end"], r["confidence"]) for lab, rs in res["entities"].items() for r in rs]
                    for lab, s, e, sc in items:
                        s, e = s + off, e + off
                        spans.append({"field": schema[lab][0], "start": s, "end": e, "text": text[s:e], "score": round(float(sc), 5)})
                secs = time.perf_counter() - tic
                out.write(json.dumps({"doc_id": doc["doc_id"], "slot": slot, "windows": len(wins), "spans": spans,
                                      "seconds": round(secs, 4)}, ensure_ascii=False) + "\n")
            out.flush()
    os.replace(tmp, dest)
    meta = dict(engine=args.engine, checkpoint=repo, revision=rev, split=args.split, keys=args.keys, window_words=args.window,
                cache_threshold=LOW, slots=slots, threads=4, device="cpu", load_seconds=round(load, 2),
                parameters=sum(p.numel() for p in module.parameters()), documents=len(docs),
                dataset_sha256=hashlib.sha256(raw).hexdigest(), platform=platform.platform(),
                packages={p: version(p) for p in ["torch", "transformers", "gliner2", "calon", "huggingface-hub"]})
    if args.engine == "calon":
        meta["released_threshold"] = model.cfg["entity_threshold"]
        meta["mixer_backend"] = "SDPBackend.MATH (CPU substitution for the CUDA-only efficient kernel)"
    dest.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{name}: {len(docs)} docs x {len(slots)} slots cached")


if __name__ == "__main__":
    main()
