"""GLiFormer 0.4B v1.5 as one more off-the-shelf extractor, run exactly like GLiNER2.5-base.

Same paragraph-aligned windows (300 words), same field descriptions (synthetic: 7 per field, keyed
by field name; CUAD and FCC: 3 per field), one structure() call per window with every field of the
document type, spans cached at a low threshold so the operating point can be chosen on calibration
with the same floor rule. Output files mirror the GLiNER caches, so the existing scorers read them:

    outputs/gliformer_named_{calibration,test,dev}.jsonl     (systems.scored_preds("gliformer"))
    outputs/cuad_gliformer_{cuad_cal,cuad_test}.jsonl        (cuad_run.system_preds("gliformer"))
    outputs/fcc_gliformer_{fcc_cal,fcc_test}.jsonl           (fcc_run.system_preds("gliformer"))

GLiFormer's public structure() output keeps only the top value per field and no score. To sweep
thresholds we record every span its structuring decoder emits (field, character offsets, score)
by wrapping StructuringDecoder._spans_to_fields, which is read-only: the wrapped method's return
value is unchanged. The span score is GLiFormer's own min(membership, field probability).

Runs in its own venv (gliformer pins transformers/gliner versions we do not want in the project venv):

    ~/.venvs/gliformer/bin/python gliformer_run.py synthetic calibration   (also test, dev)
    ~/.venvs/gliformer/bin/python gliformer_run.py cuad cuad_cal           (also cuad_test)
    ~/.venvs/gliformer/bin/python gliformer_run.py fcc fcc_cal             (also fcc_test)
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_engines import FIELDS as OFFER_FIELDS, SLOTS as OFFER_SLOTS, descriptions, windows  # noqa: E402

REPO, REV = "knowledgator/gliformer-0.4b-v1.5", "f76390db3cc8b7c7ee990f2f67bb97384b2f90d5"
LOW = 0.05
CAPTURED = []


def install_hook():
    import gliformer.processing.structuring_decoder as SD
    orig = SD.StructuringDecoder._spans_to_fields

    def hook(self, spans, texts, batch_idx):
        toks = texts[batch_idx]
        for sp in spans:
            s, e = toks.grid[sp.start][1], toks.grid[sp.end][2]
            CAPTURED.append((sp.entity_type, s, e, float(sp.score)))
        return orig(self, spans, texts, batch_idx)

    SD.StructuringDecoder._spans_to_fields = hook


def task(kind, split):
    """(docs, slots, schema_for_slot, dest, data_path)"""
    if kind == "synthetic":
        path = HERE / "data" / f"{split}.jsonl"
        if split == "dev":
            path = HERE.parent / "annotation" / "data" / "dev_pilot.jsonl"
        docs = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]

        def schema(slot):
            return {name: desc for _, (name, desc) in descriptions(slot, "named").items()}
        return docs, OFFER_SLOTS, schema, HERE / "outputs" / f"gliformer_named_{split}.jsonl", path
    mod = __import__(f"{kind}_run")
    path = HERE / "data" / f"{split}.jsonl"
    docs = list(mod.load(split).values())

    def schema(slot):
        return {f: mod.DESC[f][slot] for f in mod.FIELDS}
    return docs, mod.SLOTS, schema, HERE / "outputs" / f"{kind}_gliformer_{split}.jsonl", path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["synthetic", "cuad", "fcc"])
    ap.add_argument("split")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device", default="cpu")  # MPS fails inside gliformer 0.1.5 (float64 cast)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--label", choices=["desc", "name_desc", "name"], default="name_desc",
                    help="what the model sees per field: the description, 'name : description', or the field name only")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    from gliformer import GLiFormer
    install_hook()
    docs, slots, schema, dest, data_path = task(args.kind, args.split)
    docs = docs[:args.limit]
    if args.tag:
        dest = dest.with_name(dest.name.replace(".jsonl", f"{args.tag}.jsonl"))
    torch.set_num_threads(args.threads)
    t0 = time.perf_counter()
    model = GLiFormer.from_pretrained(snapshot_download(REPO, revision=REV), load_tokenizer=True).to(args.device).eval()
    load = time.perf_counter() - t0
    tmp = dest.with_suffix(".tmp")
    t_all = time.perf_counter()
    with torch.inference_mode(), tmp.open("w") as out:
        for i, doc in enumerate(docs):
            text = doc["text"]
            wins = windows(text, 300)
            for slot in slots:
                fields = schema(slot)
                labels = {f: (d if args.label == "desc" else f"{f} : {d}" if args.label == "name_desc" else f)
                          for f, d in fields.items()}
                back = {v: k for k, v in labels.items()}
                spec = {"$root": {labels[f]: {"$type": "text"} for f in fields}}
                spans, tic = [], time.perf_counter()
                for off, chunk in wins:
                    CAPTURED.clear()
                    model.structure(chunk, spec, threshold=LOW)
                    for lab, s, e, sc in CAPTURED:
                        f = back.get(lab)
                        if f:
                            spans.append({"field": f, "start": s + off, "end": e + off, "text": text[s + off:e + off],
                                          "score": round(sc, 5)})
                out.write(json.dumps({"doc_id": doc["doc_id"], "slot": slot, "windows": len(wins), "spans": spans,
                                      "seconds": round(time.perf_counter() - tic, 4)}, ensure_ascii=False) + "\n")
            out.flush()
            if (i + 1) % 10 == 0:
                print(f"  {i + 1}/{len(docs)} docs, {time.perf_counter() - t_all:.0f}s", flush=True)
    os.replace(tmp, dest)
    meta = dict(engine="gliformer", api="structure() with $root schema, $type text; field label per --label; spans via decoder hook", label=args.label,
                checkpoint=REPO, revision=REV, kind=args.kind, split=args.split, keys="named", window_words=300,
                cache_threshold=LOW, slots=slots, device=args.device, threads=args.threads, load_seconds=round(load, 2),
                run_seconds=round(time.perf_counter() - t_all, 1),
                parameters=sum(p.numel() for p in model.parameters()), documents=len(docs),
                dataset_sha256=hashlib.sha256(data_path.read_bytes()).hexdigest(), platform=platform.platform(),
                packages={p: version(p) for p in ["gliformer", "torch", "transformers", "gliner", "huggingface-hub"]})
    dest.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{dest.name}: {len(docs)} docs x {len(slots)} slots in {meta['run_seconds']}s")


if __name__ == "__main__":
    main()
