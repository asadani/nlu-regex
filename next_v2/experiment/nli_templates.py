"""Calibration-only check of NLI hypothesis wordings (slots d1 and d4, typed candidates).
Reports, per template, the share of present queries whose top candidate is gold."""
import json
import re

from verify import NLI, NLIScorer, SPEC, candidates, context, load_docs

TEMPLATES = {
    "answer": lambda d, c: f"«{c}» is the answer to this request: {d.strip().rstrip('.?')}.",
    "np": lambda d, c: f"«{c}» is {noun_phrase(d)}.",
    "answers": lambda d, c: f"The marked text «{c}» answers the question: {d.strip()}",
}


def noun_phrase(d):
    d = d.strip().rstrip(".?")
    d = re.sub(r"^(please\s+)?(find|identify|extract|locate|get|tell me)\s+", "", d, flags=re.I)
    d = re.sub(r"^(what|which|who|where|when|how much)\s+(is|are|will|do|does)?\s*", "", d, flags=re.I)
    return d[0].lower() + d[1:] if d else d


def main():
    docs = load_docs("calibration")
    cands = candidates("typed", docs, "calibration")
    scorer = NLIScorer(*NLI["nli-base"], "mps")
    res = {}
    for name, tpl in TEMPLATES.items():
        hits = tot = 0
        for slot in ("d1", "d4"):
            keys, pairs = [], []
            for (did, sl, f), cs in cands.items():
                if sl != slot:
                    continue
                desc = SPEC["fields"][f]["descriptions"][slot]["text"]
                for s, e, v in cs:
                    keys.append((did, f, s, e))
                    pairs.append((context(docs[did]["text"], s, e), tpl(desc, v)))
            scores = scorer.score(pairs, bs=64)
            best = {}
            for (did, f, s, e), sc in zip(keys, scores):
                if (did, f) not in best or sc > best[(did, f)][0]:
                    best[(did, f)] = (sc, s, e)
            for (did, f), (sc, s, e) in best.items():
                g = docs[did]["fields"][f]
                if g["status"] == "present":
                    tot += 1
                    hits += (s, e) in {(v["start"], v["end"]) for v in g["values"]}
        res[name] = hits / tot
        print(name, f"top-candidate accuracy on present queries {hits}/{tot} = {hits / tot:.3f}", flush=True)
    json.dump(res, open("outputs/nli_templates_calibration.json", "w"), indent=2)


if __name__ == "__main__":
    main()
