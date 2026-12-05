"""Candidate-list length as a controlled variable for the LLM "decide" role (paper TODO, section on why
decide fails for small LLMs).

Question: do small local LLMs answer null less often, on fields the letter does not state, as the
candidate list for that field gets longer?

Design (synthetic test split, description d1, the 32 "absent" variant letters: each has 4 absent and
8 present fields among the 12 used, so 128 absent and 256 present queries per condition):
    N in {1, 2, 4, 8, 16} candidates per field.
    present field: the gold occurrence + N-1 distractors; absent field: N distractors.
    distractors, in order: same-type candidates from the letter itself (typed proposer, document order,
    gold value text excluded), then same-type values labelled as a DIFFERENT field in letters of other
    families (never the queried field, so no distractor has the described role).
    Two arms:
      matched  the prompt shows exactly the passages in the fields' lists (context grows with N)
      fixed    the prompt always shows the N=16 passages; only each field's "choose from" list changes
               (separates list length from prompt length)
    Passage order is shuffled with a seed per (letter, N, arm); the prompt, system message, schema and
    Ollama settings are the ones in llm_baseline.py (decide role).

    ~/.venvs/nlu-regex/bin/python cand_length.py run qwen3.5:9b [--limit 2]
    ~/.venvs/nlu-regex/bin/python cand_length.py score          # writes outputs/cand_length.json
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
sys.path.insert(0, str(HERE))
import llm_baseline as L  # noqa: E402
from verify import FIELDS as ALL_FIELDS, FTYPE, SPEC, candidates, context, load_docs  # noqa: E402

# work_location is the only location field, so no value of another field can serve as a role-free
# distractor; it is never absent in test. It is left out of this experiment (12 fields per prompt).
FIELDS = [f for f in ALL_FIELDS if f != "work_location"]

NS = [1, 2, 4, 8, 16]
ARMS = ["matched", "fixed"]
SLOT = "d1"
MODELS = ["qwen3.5:9b", "ministral-3:8b", "gemma4:e4b", "qwen3.5:4b"]
BOOT = 1000


def gold(doc, f):
    x = doc["fields"][f]
    v = x["values"][0] if x["status"] == "present" and x["values"] else None
    return (doc["doc_id"], v["start"], v["end"], v["text"]) if v else None


def build():
    """{did: {N: {field: [passage, ...]}}}, passage = (doc_id, start, end, text)."""
    docs = load_docs("test")
    typed = candidates("typed", docs, "test")
    letters = sorted(d for d, x in docs.items() if x["variant"] == "absent")
    out = {}
    for did in letters:
        doc = docs[did]
        rng = random.Random(f"cand_length:{did}")
        out[did] = {n: {} for n in NS}
        pools = {}  # one shuffled outside pool per type, shared by that type's fields (keeps prompts short)
        for t in sorted({FTYPE[f] for f in FIELDS}):
            pools[t] = [(h, (o, x["values"][0]["start"], x["values"][0]["end"], x["values"][0]["text"]))
                        for o, od in sorted(docs.items()) if od["family_id"] != doc["family_id"]
                        for h, x in od["fields"].items()
                        if h in FIELDS and FTYPE[h] == t and x["status"] == "present" and x["values"]]
            rng.shuffle(pools[t])
        for f in FIELDS:
            g = gold(doc, f)
            gtext = g[3] if g else None
            own = [(did, s, e, v) for s, e, v in typed[(did, "d0", f)] if v != gtext]
            pool = [c for h, c in pools[FTYPE[f]] if h != f and c[3] != gtext]
            distract = own + pool
            for n in NS:
                k = n - (1 if g else 0)
                out[did][n][f] = ([g] if g else []) + distract[:k]
                assert len(out[did][n][f]) == n, (did, f, n)
    return docs, out


def prompt(docs, lists, shown, seed):
    """Same wording and schema as llm_baseline.decide_prompt; passages may come from other letters."""
    desc = {f: SPEC["fields"][f]["descriptions"][SLOT]["text"] for f in FIELDS}
    k = L.keys_for(FIELDS)
    occ = sorted(set(shown))
    random.Random(seed).shuffle(occ)
    cid = {c: f"C{i + 1}" for i, c in enumerate(occ)}
    clines = "\n".join(f"{cid[c]}: {context(docs[c[0]]['text'], c[1], c[2], 200)}" for c in occ)
    flines = "\n".join(f"- {k[f]}: {desc[f]} (choose from: {', '.join(sorted((cid[c] for c in lists[f]), key=lambda s: int(s[1:])))})"
                       for f in FIELDS)
    user = (f"Candidate passages from one document. In each, the candidate value is marked «like this».\n\n{clines}\n\n"
            f"Fields:\n{flines}\n\n"
            "For each field, answer the id of the candidate occurrence that has exactly the described role, "
            "or null if none of the listed candidates has that role.\n"
            "Answer with JSON only: {" + ", ".join(f'"{k[f]}": "C.." or null' for f in FIELDS) + "}")
    schema = {"type": "object",
              "properties": {k[f]: {"anyOf": [{"type": "null"}, {"type": "string", "enum": [cid[c] for c in lists[f]]}]}
                             for f in FIELDS},
              "required": [k[f] for f in FIELDS]}
    return user, schema, {v: c for c, v in cid.items()}


def dest(model):
    return OUT / f"candlen_{L.slug('ollama', model)}.jsonl"


def run(args):
    docs, plan = build()
    path = dest(args.model)
    done = set()
    if path.exists():
        done = {(r["doc_id"], r["n"], r["arm"]) for r in map(json.loads, path.read_text().splitlines()) if r.get("answers") is not None}
    letters = sorted(plan)[: args.limit or None]
    todo = [(d, n, a) for d in letters for n in NS for a in ARMS if (d, n, a) not in done and not (a == "fixed" and n == 16)]
    print(f"{path.name}: {len(todo)} calls to make ({len(done)} cached)", flush=True)
    k = L.keys_for(FIELDS)
    with path.open("a") as out:
        for i, (did, n, arm) in enumerate(todo, 1):
            lists = plan[did][n]
            shown = [c for f in FIELDS for c in (plan[did][16][f] if arm == "fixed" else lists[f])]
            user, schema, idmap = prompt(docs, lists, shown, f"{did}:{n}:{arm}")
            num_ctx = min(131072, max(4096, int(len(user) / 3) + 1024))
            t0 = time.perf_counter()
            try:
                raw, usage = L.ollama_call(args.model, L.SYSTEM, user, schema, num_ctx)
            except Exception as e:  # retried on the next run
                print(f"  error {did} N={n} {arm}: {e!r}", flush=True)
                continue
            parsed = L.parse_json(raw)
            answers = None
            if parsed is not None:
                answers = {}
                for f in FIELDS:
                    c = idmap.get(parsed.get(k[f])) if isinstance(parsed.get(k[f]), str) else None
                    answers[f] = list(c) if c else None
            g = {f: (list(x) if (x := gold(docs[did], f)) else None) for f in FIELDS}
            out.write(json.dumps({"ts": round(time.time(), 1), "doc_id": did, "n": n, "arm": arm, "model": args.model,
                                  "answers": answers, "gold": g, "passages": len(set(shown)), "prompt_chars": len(user),
                                  "seconds": round(time.perf_counter() - t0, 2), "num_ctx": num_ctx, **usage,
                                  **({} if parsed is not None else {"raw": raw[:2000]})}, ensure_ascii=False) + "\n")
            out.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}", flush=True)


def rows_of(model):
    """One row per (letter, N, arm, field). The fixed arm at N=16 is the matched arm at N=16 (same prompt)."""
    path = dest(model)
    if not path.exists():
        return []
    out = []
    for r in map(json.loads, path.read_text().splitlines()):
        if r.get("answers") is None:
            continue
        for arm in (ARMS if r["n"] == 16 else [r["arm"]]):
            for f in FIELDS:
                a, g = r["answers"][f], r["gold"][f]
                out.append({"doc": r["doc_id"], "n": r["n"], "arm": arm, "field": f, "absent": g is None,
                            "answered": a is not None, "correct": g is not None and a == g})
    return out


def rates(rows):
    ab = [x for x in rows if x["absent"]]
    pr = [x for x in rows if not x["absent"]]
    return {"absent_fp": sum(x["answered"] for x in ab) / len(ab) if ab else None,
            "present_acc": sum(x["correct"] for x in pr) / len(pr) if pr else None,
            "present_null": sum(not x["answered"] for x in pr) / len(pr) if pr else None,
            "n_absent": len(ab), "n_present": len(pr)}


def score(_args):
    res = {"_note": "measured locally; synthetic test, d1, 32 absent-variant letters; bootstrap over letters "
                    f"({BOOT} draws, seed 0); delta = N16 - N1", "models": {}}
    rng = random.Random(0)
    for model in MODELS:
        rows = rows_of(model)
        if not rows:
            continue
        docs = sorted({x["doc"] for x in rows})
        by_doc = {}
        for x in rows:
            by_doc.setdefault(x["doc"], []).append(x)
        m = {}
        for arm in ARMS:
            cells = {n: rates([x for x in rows if x["arm"] == arm and x["n"] == n]) for n in NS}
            draws = []
            for _ in range(BOOT):
                sample = [x for d in (rng.choice(docs) for _ in docs) for x in by_doc[d] if x["arm"] == arm]
                r1 = rates([x for x in sample if x["n"] == 1])
                r16 = rates([x for x in sample if x["n"] == 16])
                if r1["absent_fp"] is not None and r16["absent_fp"] is not None:
                    draws.append((r16["absent_fp"] - r1["absent_fp"], r16["present_acc"] - r1["present_acc"]))
            q = lambda v: [round(sorted(v)[int(0.025 * len(v))], 3), round(sorted(v)[int(0.975 * len(v)) - 1], 3)] if v else None
            m[arm] = {"by_n": cells, "delta_absent_fp_ci95": q([d[0] for d in draws]),
                      "delta_present_acc_ci95": q([d[1] for d in draws]), "letters": len(docs)}
        res["models"][model] = m
    (OUT / "cand_length.json").write_text(json.dumps(res, indent=2) + "\n")
    for model, m in res["models"].items():
        for arm, a in m.items():
            fp = " ".join(f"{n}:{c['absent_fp']:.2f}" for n, c in a["by_n"].items() if c["absent_fp"] is not None)
            acc = " ".join(f"{n}:{c['present_acc']:.2f}" for n, c in a["by_n"].items() if c["present_acc"] is not None)
            print(f"{model:16s} {arm:8s} absentFP {fp} | Δ{a['delta_absent_fp_ci95']} || presentAcc {acc}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("model")
    r.add_argument("--limit", type=int, default=0)
    sub.add_parser("score")
    sub.add_parser("check")
    args = ap.parse_args()
    if args.cmd == "check":
        docs, plan = build()
        did = sorted(plan)[0]
        for n in NS:
            own = sum(c[0] == did for f in FIELDS for c in plan[did][n][f])
            tot = sum(len(plan[did][n][f]) for f in FIELDS)
            u, _, _ = prompt(docs, plan[did][n], [c for f in FIELDS for c in plan[did][n][f]], "x")
            print(f"N={n}: {tot} list entries, {own} from the letter itself, prompt {len(u)} chars")
        print(u[:1500])
        return
    {"run": run, "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
