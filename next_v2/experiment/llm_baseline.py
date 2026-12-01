"""P1: LLM baselines on the existing test sets, in two roles (FOLLOWUP_PLAN.md section 2).

Roles (one call per document per description slot, JSON output, temperature 0):
    extract  end-to-end: the document plus every field description; the model copies each value
             and a short quote around it, or null. Values are located by string match (the quote
             picks the occurrence), so the existing scorers apply unchanged.
    decide   decision model: the same candidate occurrences our verifiers scored (typed proposer on
             offer letters, date regex on CUAD), each with ~400 characters of context; the model
             picks one candidate id per field or null. Only the decision step differs from the
             fine-tuned verifier.

Fields are keyed F01..F13 in the prompt, so the field name never leaks: only the description of
the current slot tells the model what to find.

Backends:
    ollama      local (default http://localhost:11434), think disabled, JSON schema output
    openrouter  key from $OPENROUTER_API_KEY or the macOS Keychain (service "openrouter");
                every response's usage is appended to outputs/openrouter_spend.jsonl and the run
                stops before cumulative spend reaches $4.00. Only synthetic or public documents.

    ~/.venvs/nlu-regex/bin/python llm_baseline.py run ollama qwen3.5:4b extract test [--limit 10]
    ~/.venvs/nlu-regex/bin/python llm_baseline.py score
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
SPEND_LOG = OUT / "openrouter_spend.jsonl"
SPEND_STOP = 4.00
NULLISH = {"", "null", "none", "n/a", "na", "not stated", "not specified", "not mentioned"}
CUAD_CAP = 60000
FCC_DECIDE_WIDTH = 60  # ~450 candidates per invoice: shorter contexts keep the decide prompt within ~40k tokens  # characters of contract shown in the extract role (covers 174/177 test gold dates)

SYSTEM = ("You extract fields from documents. A field is defined only by its description. "
          "Several values in a document can have the same type (two organisations, two dates, two people); "
          "return only the one whose role matches the description. "
          "If the document does not state the described field, answer null, even when a similar-looking value is present. "
          "Never guess.")


# ---------- tasks ----------
def offer_task(split):
    sys.path.insert(0, str(HERE))
    from verify import FIELDS, SLOTS, SPEC, load_docs
    docs = load_docs(split)
    desc = {slot: {f: SPEC["fields"][f]["descriptions"][slot]["text"] for f in FIELDS} for slot in SLOTS}
    return docs, FIELDS, SLOTS, desc


def cuad_task(split):
    sys.path.insert(0, str(HERE))
    from cuad_run import DESC, FIELDS, SLOTS, load
    docs = load(split)
    return docs, FIELDS, SLOTS, {slot: {f: DESC[f][slot] for f in FIELDS} for slot in SLOTS}


def fcc_task(split):
    sys.path.insert(0, str(HERE))
    from fcc_run import DESC, FIELDS, SLOTS, load
    docs = load(split)
    return docs, FIELDS, SLOTS, {slot: {f: DESC[f][slot] for f in FIELDS} for slot in SLOTS}


def task(split):
    if split.startswith("fcc"):
        return fcc_task(split)
    return cuad_task(split) if split.startswith("cuad") else offer_task(split)


def keys_for(fields):
    return {f: f"F{i + 1:02d}" for i, f in enumerate(fields)}


def decide_candidates(split, docs):
    """{(doc_id, field): [(start, end, text)]} -- identical to the verifier's candidates."""
    sys.path.insert(0, str(HERE))
    if split.startswith("fcc"):
        from fcc_prep import FIELDS, FTYPE, candidates as typed
        out = {}
        for did, d in docs.items():
            by_type = {t: [c for c in typed(d["text"], t) if c[1] <= CUAD_CAP] for t in ("org", "money")}  # same window as extract
            for f in FIELDS:
                out[(did, f)] = by_type[FTYPE[f]]
        return out
    if split.startswith("cuad"):
        from cuad_prep import candidates as dates
        from cuad_run import FIELDS
        out = {}
        for did, d in docs.items():
            cs = dates(d["text"])
            for f in FIELDS:
                out[(did, f)] = cs
        return out
    from verify import candidates
    cands = candidates("typed", docs, split)
    return {(did, f): cs for (did, slot, f), cs in cands.items() if slot == "d0"}  # typed is slot-independent


def extract_prompt(text, fields, desc, cap=None):
    k = keys_for(fields)
    shown = text if cap is None else text[:cap]
    lines = "\n".join(f"- {k[f]}: {desc[f]}" for f in fields)
    schema_hint = ", ".join(f'"{k[f]}": {{"value": "...", "quote": "..."}} or null' for f in fields)
    user = (f"Document:\n<<<\n{shown}\n>>>\n\nFields:\n{lines}\n\n"
            "For each field, copy its value exactly as written in the document (character for character), and a quote "
            "of about 10 to 20 words copied exactly from the document around that occurrence. "
            "Use null if the document does not state the field.\n"
            f"Answer with JSON only: {{{schema_hint}}}")
    field_schema = {"anyOf": [{"type": "null"},
                              {"type": "object", "properties": {"value": {"type": "string"}, "quote": {"type": "string"}},
                               "required": ["value", "quote"]}]}
    schema = {"type": "object", "properties": {k[f]: field_schema for f in fields}, "required": [k[f] for f in fields]}
    return user, schema


def decide_prompt(text, fields, desc, cand_by_field, width=200):
    sys.path.insert(0, str(HERE))
    from verify import context
    k = keys_for(fields)
    occ = sorted({c for f in fields for c in cand_by_field[f]})
    cid = {c: f"C{i + 1}" for i, c in enumerate(occ)}
    clines = "\n".join(f"{cid[c]}: {context(text, c[0], c[1], width)}" for c in occ) or "(no candidates)"
    flines = "\n".join(f"- {k[f]}: {desc[f]} (choose from: {', '.join(cid[c] for c in cand_by_field[f]) or 'none'})"
                       for f in fields)
    user = (f"Candidate passages from one document. In each, the candidate value is marked «like this».\n\n{clines}\n\n"
            f"Fields:\n{flines}\n\n"
            "For each field, answer the id of the candidate occurrence that has exactly the described role, "
            "or null if none of the listed candidates has that role.\n"
            "Answer with JSON only: {" + ", ".join(f'"{k[f]}": "C.." or null' for f in fields) + "}")
    schema = {"type": "object",
              "properties": {k[f]: {"anyOf": [{"type": "null"}, {"type": "string", "enum": [cid[c] for c in cand_by_field[f]] or ["none"]}]}
                             for f in fields},
              "required": [k[f] for f in fields]}
    return user, schema, {v: c for c, v in cid.items()}


# ---------- answer -> span ----------
def norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


def locate(text, value, quote):
    """(start, end) of the value in the text; the quote picks the occurrence. None if not found."""
    if not value:
        return None
    occ = [m.start() for m in re.finditer(re.escape(value), text)]
    if not occ:  # tolerate whitespace and case differences
        pat = r"\s+".join(re.escape(w) for w in value.split())
        found = list(re.finditer(pat, text, flags=re.I))
        if not found:
            return None
        occ_spans = [(m.start(), m.end()) for m in found]
    else:
        occ_spans = [(i, i + len(value)) for i in occ]
    if len(occ_spans) > 1 and quote:
        qpat = r"\s+".join(re.escape(w) for w in quote.split())
        q = re.search(qpat, text, flags=re.I)
        if q:
            inside = [sp for sp in occ_spans if q.start() <= sp[0] and sp[1] <= q.end()]
            if inside:
                return inside[0]
            return min(occ_spans, key=lambda sp: abs(sp[0] - q.start()))
    return occ_spans[0]


def parse_json(s):
    s = s.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    return None


# ---------- backends ----------
def ollama_call(model, system, user, schema, num_ctx):
    body = {"model": model, "stream": False, "think": False, "format": schema,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": 0, "seed": 0, "num_ctx": num_ctx}}
    req = urllib.request.Request(os.environ.get("OLLAMA_HOST", "http://localhost:11434") + "/api/chat",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        res = json.loads(r.read())
    return res["message"]["content"], {"prompt_tokens": res.get("prompt_eval_count"),
                                       "completion_tokens": res.get("eval_count"), "cost": 0.0}


def openrouter_key():
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        try:
            key = subprocess.run(["security", "find-generic-password", "-a", os.environ["USER"], "-s", "openrouter", "-w"],
                                 capture_output=True, text=True, check=True).stdout.strip()
        except (subprocess.CalledProcessError, KeyError):
            key = None
    if not key:
        raise SystemExit("No OpenRouter key: set OPENROUTER_API_KEY or add Keychain item 'openrouter'.")
    return key


def spent():
    if not SPEND_LOG.exists():
        return 0.0
    return sum(json.loads(l).get("cost") or 0.0 for l in SPEND_LOG.read_text().splitlines() if l.strip())


def api_usage(key):
    """Spend OpenRouter reports for this key (includes calls that timed out on our side)."""
    req = urllib.request.Request("https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return float(json.loads(r.read())["data"]["usage"])


def openrouter_call(model, system, user, schema, num_ctx, key, json_mode="schema"):
    if spent() >= SPEND_STOP:
        raise SystemExit(f"Budget stop: logged OpenRouter spend {spent():.4f} >= ${SPEND_STOP}")
    body = {"model": model, "temperature": 0, "seed": 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": ({"type": "json_schema", "json_schema": {"name": "answer", "strict": False, "schema": schema}}
                                if json_mode == "schema" else {"type": "json_object"}),
            "usage": {"include": True}}
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}",
                                          "X-Title": "role-extraction-research"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                res = json.loads(r.read())
            break
        except urllib.error.HTTPError as e:
            if e.code in (429, 502, 503) and attempt < 4:
                time.sleep(10 * (attempt + 1))
                continue
            raise
    u = res.get("usage", {})
    usage = {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"), "cost": u.get("cost") or 0.0}
    with SPEND_LOG.open("a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": model, **usage}) + "\n")
    return res["choices"][0]["message"]["content"] or "", usage


# ---------- run ----------
def slug(backend, model):
    return backend + "-" + re.sub(r"[^A-Za-z0-9.]+", "-", model).strip("-")


def run(args):
    docs, fields, slots, desc = task(args.split)
    slots = args.slots or slots
    dest = OUT / f"llm_{slug(args.backend, args.model)}{args.tag}_{args.role}_{args.split}.jsonl"
    done = set()
    if dest.exists():
        done = {(r["doc_id"], r["slot"]) for r in map(json.loads, dest.read_text().splitlines()) if r.get("answers") is not None}
    cands = decide_candidates(args.split, docs) if args.role == "decide" else None
    key = openrouter_key() if args.backend == "openrouter" else None
    if key and api_usage(key) >= SPEND_STOP:
        raise SystemExit(f"Budget stop: OpenRouter reports usage >= ${SPEND_STOP}")
    ids = sorted(docs)
    if args.limit:
        ids = ids[:: max(1, len(ids) // args.limit)][: args.limit]  # spread over families
    todo = [(did, slot) for did in ids for slot in slots if (did, slot) not in done]
    print(f"{dest.name}: {len(todo)} calls to make ({len(done)} cached)", flush=True)
    cap = CUAD_CAP if args.split.startswith(("cuad", "fcc")) else None
    with dest.open("a") as out:
        for n, (did, slot) in enumerate(todo, 1):
            text = docs[did]["text"]
            if args.role == "extract":
                user, schema = extract_prompt(text, fields, desc[slot], cap)
                idmap = None
            else:
                user, schema, idmap = decide_prompt(text, fields, desc[slot], {f: cands[(did, f)] for f in fields},
                                                    width=FCC_DECIDE_WIDTH if args.split.startswith("fcc") else 200)
            num_ctx = min(131072, max(4096, int(len(user) / 3) + 1024))
            t0 = time.perf_counter()
            try:
                if args.backend == "ollama":
                    raw, usage = ollama_call(args.model, SYSTEM, user, schema, num_ctx)
                else:
                    raw, usage = openrouter_call(args.model, SYSTEM, user, schema, num_ctx, key, args.json_mode)
            except SystemExit:
                raise
            except Exception as e:  # keep going; the row is retried on the next run
                print(f"  error {did} {slot}: {e!r}", flush=True)
                continue
            secs = time.perf_counter() - t0
            parsed = parse_json(raw)
            answers = {}
            k = keys_for(fields)
            for f in fields:
                a = (parsed or {}).get(k[f])
                if args.role == "extract":
                    if isinstance(a, dict) and isinstance(a.get("value"), str) and norm(a["value"]) not in NULLISH:
                        sp = locate(text, a["value"], a.get("quote", ""))
                        answers[f] = {"value": a["value"], "quote": a.get("quote", ""),
                                      "start": sp[0] if sp else None, "end": sp[1] if sp else None}
                    else:
                        answers[f] = None
                else:
                    c = idmap.get(a) if isinstance(a, str) else None
                    answers[f] = {"value": c[2], "start": c[0], "end": c[1]} if c else None
            row = {"ts": round(time.time(), 1), "doc_id": did, "slot": slot, "answers": answers if parsed is not None else None,
                   "parse_ok": parsed is not None, "seconds": round(secs, 2), "num_ctx": num_ctx, **usage,
                   "model": args.model, "backend": args.backend}
            if parsed is None:
                row["raw"] = raw[:2000]
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            if n % 10 == 0 or n == len(todo):
                extra = f" spend ${spent():.4f}" if args.backend == "openrouter" else ""
                print(f"  {n}/{len(todo)} last {secs:.1f}s{extra}", flush=True)


# ---------- score ----------
def preds_from(path):
    preds, rows = {}, [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    for r in rows:
        for f, a in (r["answers"] or {}).items():
            if a is None:
                continue
            s, e = (a["start"], a["end"]) if a.get("start") is not None else (-1, -1)  # unlocatable: wrong answer
            preds[(r["doc_id"], r["slot"], f)] = {"start": s, "end": e, "text": a["value"], "score": 1.0}
    return preds, rows


def score(args):
    sys.path.insert(0, str(HERE))
    import cuad_run
    import fcc_run
    import score as offer_score
    res = {"_note": "measured locally; LLM outputs used as returned (no threshold)", "runs": {}}
    for path in sorted(OUT.glob("llm_*.jsonl")):
        name = path.stem[len("llm_"):]
        split = next(s for s in ("fcc_test", "fcc_cal", "cuad_test", "cuad_cal", "calibration", "test", "dev") if name.endswith("_" + s))
        preds, rows = preds_from(path)
        secs = sorted(r["seconds"] for r in rows)
        meta = {"calls": len(rows), "parse_fail": sum(not r["parse_ok"] for r in rows),
                "unlocated": sum(1 for p in preds.values() if p["start"] == -1),
                "p50_s": statistics.median(secs) if secs else None,
                "p95_s": secs[int(0.95 * (len(secs) - 1))] if secs else None,
                "prompt_tokens": sum(r.get("prompt_tokens") or 0 for r in rows),
                "completion_tokens": sum(r.get("completion_tokens") or 0 for r in rows),
                "cost": round(sum(r.get("cost") or 0 for r in rows), 4)}
        done = {r["doc_id"] for r in rows}
        if split.startswith("fcc"):
            if len(done) < len(fcc_run.load(split)):
                meta["partial"] = True
            s = fcc_run.evaluate(preds, split, 0.0, boot=1000, slots=sorted({r["slot"] for r in rows}))
            line = f"{fcc_run.fmt(s)}"
        elif split.startswith("cuad"):
            if len(done) < 102 and split == "cuad_test":
                meta["partial"] = True
            s = cuad_run.evaluate(preds, split, 0.0, boot=1000, slots=sorted({r["slot"] for r in rows}))
            line = (f"R {s['recall']:.3f} worst {s['worst_slot_recall']:.3f} FP {s['fp_rate']:.3f} F1 {s['f1']:.3f} "
                    f"both {s['both_right']}/{s['both_n']}")
        else:
            docs, _ = offer_score.load_split(split)
            if len(done) < len(docs):
                meta["partial"] = True
            slots = sorted({r["slot"] for r in rows})
            s = offer_score.evaluate(preds, split, slots=slots, boot=1000)
            if split == "dev":
                s["employer_agency"] = offer_score.evaluate(preds, "dev", slots=slots, fields=["employer", "recruitment_agency"])
            line = (f"R {s['recall']:.3f} worst {s['worst_slot_recall']:.3f} FP {s['fp_rate']:.3f} F1 {s['f1']:.3f} "
                    f"swap {s['swap_both']}/{s['swap_n']} ground {s['grounding']}")
        s["meta"] = meta
        res["runs"][name] = s
        print(f"{name:55s} {line} | calls {meta['calls']} parsefail {meta['parse_fail']} unlocated {meta['unlocated']} "
              f"p50 {meta['p50_s']}s p95 {meta['p95_s']}s{' PARTIAL' if meta.get('partial') else ''}")
    (OUT / "llm_results.json").write_text(json.dumps(res, indent=2, default=list) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("backend", choices=["ollama", "openrouter"])
    r.add_argument("model")
    r.add_argument("role", choices=["extract", "decide"])
    r.add_argument("split")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--slots", nargs="*")
    r.add_argument("--json-mode", default="schema", choices=["schema", "object"])
    r.add_argument("--tag", default="", help="suffix for the output file, e.g. -probe")
    sub.add_parser("score")
    args = ap.parse_args()
    run(args) if args.cmd == "run" else score(args)


if __name__ == "__main__":
    main()
