"""Run one frozen checkpoint on the English offer-letter pilot."""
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
from torch.nn.attention import SDPBackend, sdpa_kernel
from huggingface_hub import hf_hub_download
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent
CHECKPOINTS = {
    "gliner": ("fastino/gliner2.5-base-v1", "07d99c0ba5d15cb3b24e0a236fa99bdd4ef87a5c"),
    "calon": ("calon-ai/calon-0.6b", "7b7397e1dbb7466f8377d4f4316f3e6f0b6430ad"),
}
FIELDS = {
    "employer": "The organisation that will employ the candidate under this offer of appointment.",
    "recruiter": "The external recruitment agency that sourced or placed the candidate for this appointment.",
}


def cpu_kernel(backends, *args, **kwargs):
    if backends == [SDPBackend.EFFICIENT_ATTENTION]:
        backends = [SDPBackend.MATH]
    return sdpa_kernel(backends, *args, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=CHECKPOINTS)
    args = parser.parse_args()
    engine = args.engine
    repo, revision = CHECKPOINTS[engine]
    data = (ROOT / "offer_letters.jsonl").read_bytes()
    docs = [json.loads(line) for line in data.splitlines()]
    torch.set_num_threads(4)
    started = time.perf_counter()
    path = snapshot_download(repo, revision=revision)
    if engine == "gliner":
        from gliner2 import AutoExtractor
        model = AutoExtractor.from_pretrained(path).to("cpu").eval()
        module = model
    else:
        from calon.model.pipeline import CalOn
        model = CalOn.from_pretrained(path, device="cpu")
        module = model.model
    load_seconds = time.perf_counter() - started
    cache = ROOT / "outputs"
    cache.mkdir(exist_ok=True)
    destination = cache / f"{engine}.jsonl"
    temporary = destination.with_suffix(".tmp")
    with torch.inference_mode(), temporary.open("w") as out:
        for doc in docs:
            text = doc["text"]
            tic = time.perf_counter()
            if engine == "gliner":
                raw = model.extract_entities(text, FIELDS, include_spans=True, include_confidence=True)
                spans = [dict(item, label=label) for label, items in raw["entities"].items() for item in items]
            else:
                # The pinned CalOn mixer requests a CUDA-only kernel. Its SDPA
                # equation, weights, thresholds and decoder are identical on CPU.
                with patch("torch.nn.attention.sdpa_kernel", cpu_kernel):
                    raw = model.extract_entities(text, FIELDS)
                spans = raw
            elapsed = time.perf_counter() - tic
            for item in spans:
                assert text[item["start"]:item["end"]] == item["text"]
            out.write(json.dumps(dict(id=doc["id"], raw=raw, seconds=elapsed), ensure_ascii=False) + "\n")
    os.replace(temporary, destination)
    meta = dict(checkpoint=repo, revision=revision, fields=FIELDS, device="cpu", threads=4,
                parameters=sum(p.numel() for p in module.parameters()), load_seconds=load_seconds,
                dataset_sha256=hashlib.sha256(data).hexdigest(), documents=len(docs),
                platform=platform.platform(), packages={p:version(p) for p in
                    ["torch", "transformers", "gliner2", "calon", "huggingface-hub"]})
    if engine == "calon":
        encoder_dir = Path(hf_hub_download(model.cfg["encoder"], "config.json", local_files_only=True)).parent
        meta.update(encoder=model.cfg["encoder"], encoder_revision=encoder_dir.name, mixer_backend="SDPBackend.MATH")
    (cache / f"{engine}.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{engine}: cached {len(docs)} documents", flush=True)


if __name__ == "__main__":
    main()
