"""End-to-end CPU latency per letter, batch one, all 13 fields for one description slot.

Measures each pipeline on the test letters (excluding model load, which is reported
separately), with 4 threads and nothing else running. Reports p50/p95 per letter, peak
resident memory and cold load time.

    ~/.venvs/nlu-regex/bin/python bench.py gliner calon hybrid typed+trained
"""
import json
import resource
import statistics
import sys
import time
from pathlib import Path
from unittest.mock import patch

import torch

from run_engines import CHECKPOINTS, TYPES, cpu_kernel, descriptions, windows
from verify import FIELDS, FTYPE, SPEC, context, local_snapshot, occurrences

HERE = Path(__file__).resolve().parent
SLOT = "d1"


def load_gliner():
    from gliner2 import AutoExtractor
    return AutoExtractor.from_pretrained(local_snapshot(*CHECKPOINTS["gliner"])).to("cpu").eval()


def load_calon():
    from calon.model.pipeline import CalOn
    return CalOn.from_pretrained(local_snapshot(*CHECKPOINTS["calon"]), device="cpu")


def run_schema(model, text, schema, calon=False):
    out = []
    for off, chunk in windows(text, 300):
        if calon:
            with patch("torch.nn.attention.sdpa_kernel", cpu_kernel):
                res = model.extract_entities(chunk, schema)
            out += [(r["label"], r["start"] + off, r["end"] + off, r["score"]) for r in res]
        else:
            res = model.extract_entities(chunk, schema, threshold=0.05, include_spans=True, include_confidence=True)
            out += [(lab, r["start"] + off, r["end"] + off, r["confidence"]) for lab, rs in res["entities"].items() for r in rs]
    return out


def main():
    which = sys.argv[1:]
    docs = [json.loads(l) for l in (HERE / "data" / "test.jsonl").read_text().splitlines()]
    torch.set_num_threads(4)
    schema = {k: d for k, (_, d) in descriptions(SLOT, "named").items()}
    results = {}
    for pipe in which:
        t0 = time.perf_counter()
        g = load_gliner() if pipe in ("gliner", "hybrid", "typed+trained") else None
        c = load_calon() if pipe in ("calon", "hybrid") else None
        tok = clf = None
        if pipe == "typed+trained":
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            path = HERE / "models" / "verifier-small"
            tok = AutoTokenizer.from_pretrained(path)
            clf = AutoModelForSequenceClassification.from_pretrained(path).eval()
        load = time.perf_counter() - t0
        times = []
        with torch.inference_mode():
            for d in docs:
                text = d["text"]
                tic = time.perf_counter()
                if pipe in ("gliner", "hybrid"):
                    run_schema(g, text, schema)
                if pipe in ("calon", "hybrid"):
                    run_schema(c, text, schema, calon=True)
                if pipe == "typed+trained":
                    spans = run_schema(g, text, TYPES)
                    vals = {}
                    for lab, s, e, sc in spans:
                        if sc >= 0.1:
                            vals.setdefault(lab, set()).add(text[s:e])
                    pairs = []
                    for f in FIELDS:
                        desc = SPEC["fields"][f]["descriptions"][SLOT]["text"]
                        for v in vals.get(FTYPE[f], ()):
                            for s, e in occurrences(text, v):
                                pairs.append((desc, context(text, s, e)))
                    for i in range(0, len(pairs), 64):
                        b = pairs[i:i + 64]
                        enc = tok([x for x, _ in b], [y for _, y in b], truncation="only_second", max_length=256,
                                  padding=True, return_tensors="pt")
                        clf(**enc)
                times.append(time.perf_counter() - tic)
        times.sort()
        results[pipe] = {"letters": len(times), "p50_ms": round(1000 * statistics.median(times)),
                         "p95_ms": round(1000 * times[int(0.95 * len(times)) - 1]), "max_ms": round(1000 * times[-1]),
                         "cold_load_s": round(load, 1),
                         "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)}
        print(pipe, results[pipe], flush=True)
        del g, c, clf
    dest = HERE / "outputs" / "latency.json"
    old = json.loads(dest.read_text()) if dest.exists() else {}
    old.update(results)
    dest.write_text(json.dumps(dict(old, _note="CPU, 4 threads, batch one, slot d1, test split; peak RSS is "
                                    "cumulative for the process, so run each pipeline in its own process for exact memory"), indent=2) + "\n")


if __name__ == "__main__":
    main()
