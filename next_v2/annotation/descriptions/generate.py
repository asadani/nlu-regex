"""Generate candidate field descriptions (d2-d4) with a local model through Ollama.

The model sees only the document type, the short field label (d0) and a persona. It never
sees d1, the annotator notes, or any letter, so its wording is independent of them.

Usage (from next_v2/annotation):
    python3 descriptions/generate.py                       # all fields -> descriptions/candidates.json
    python3 descriptions/generate.py --fields employer     # one field
    python3 descriptions/generate.py --slots d3            # only the developer persona
    python3 descriptions/generate.py --batch-prompt --persona hr_ops   # paste-ready prompt for a chat model
    python3 descriptions/generate.py --import reply.json --slot d2 --author codex/hr_ops
    python3 descriptions/generate.py --apply               # copy reviewed candidates into fields.json

Review candidates.json before --apply: delete any description that is wrong, names an
example value, or describes a different field. --apply fills only empty slots unless
--overwrite is given.
"""
import argparse
import json
import re
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIELDS = HERE.parent / "fields.json"
CANDIDATES = HERE / "candidates.json"
_BLOCKS = [b.split("```", 1)[0] for b in (HERE / "PROMPT.md").read_text().split("```text\n")[1:]]
PROMPT, BATCH_PROMPT = _BLOCKS[0], _BLOCKS[1]
PERSONAS = {
    "d2": ("hr_ops", "an HR operations specialist who processes offer letters every day and uses precise HR terms"),
    "d3": ("developer", "a software developer writing a quick, terse query for a text-extraction tool"),
    "d4": ("candidate", "a job candidate reading their own offer letter, using plain everyday words; English is their second language"),
}


def ask(model, prompt, seed, url):
    body = json.dumps({"model": model, "prompt": prompt, "stream": False, "think": False,
                       "options": {"temperature": 0.8, "seed": seed}}).encode()
    req = urllib.request.Request(f"{url}/api/generate", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())["response"]


def clean(raw):
    line = next((l for l in raw.strip().splitlines() if l.strip()), "")
    return line.strip().strip('"“”\'').strip()


def acceptable(text, label):
    words = len(text.split())
    if not 3 <= words <= 30:
        return False
    if re.search(r"\d", text):  # an example value or a number leaked in
        return False
    if text.lower().rstrip(".") == label.lower():
        return False
    return True


def generate(args):
    spec = json.loads(FIELDS.read_text())
    names = args.fields or list(spec["fields"])
    out = json.loads(CANDIDATES.read_text()) if CANDIDATES.exists() else {}
    slots = args.slots or list(PERSONAS)
    for name in names:
        label = spec["fields"][name]["descriptions"]["d0"]["text"]
        for slot, (pid, persona) in PERSONAS.items():
            if slot not in slots:
                continue
            prompt = PROMPT.format(persona=persona, label=label)
            text = ""
            for attempt in range(4):
                text = clean(ask(args.model, prompt, args.seed + attempt, args.url))
                if acceptable(text, label):
                    break
            else:
                text = None
            out.setdefault(name, {})[slot] = {"text": text, "author": f"{args.model}/{pid}",
                                              "model": args.model, "persona": pid}
            print(f"{name:22s} {slot} [{pid}] {text}")
    CANDIDATES.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")


def batch_prompt(args):
    spec = json.loads(FIELDS.read_text())
    persona = dict(PERSONAS.values())[args.persona]
    names = args.fields or list(spec["fields"])
    items = "\n".join(f"- {name}: {spec['fields'][name]['descriptions']['d0']['text']}" for name in names)
    print(BATCH_PROMPT.format(persona=persona, items=items).strip())


def import_reply(args):
    spec = json.loads(FIELDS.read_text())
    raw = Path(args.import_file).read_text()
    match = re.search(r"\{.*\}", raw, re.S)  # tolerate code fences or text around the JSON
    if not match:
        raise SystemExit(f"no JSON object found in {args.import_file}")
    reply = json.loads(match.group(0))
    out = json.loads(CANDIDATES.read_text()) if CANDIDATES.exists() else {}
    taken = rejected = 0
    for name, text in reply.items():
        if name not in spec["fields"]:
            print(f"skip unknown field {name!r}")
            continue
        text = clean(str(text))
        label = spec["fields"][name]["descriptions"]["d0"]["text"]
        if not acceptable(text, label):
            print(f"REJECT {name}: {text!r} (3-30 words, no digits, not just the label)")
            rejected += 1
            continue
        out.setdefault(name, {})[args.slot] = {"text": text, "author": args.author, "source": "import"}
        taken += 1
    missing = sorted(set(spec["fields"]) - set(reply))
    CANDIDATES.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(f"imported {taken} into slot {args.slot}, rejected {rejected}, missing {missing or 'none'}")


def apply(args):
    spec = json.loads(FIELDS.read_text())
    cands = json.loads(CANDIDATES.read_text())
    changed = 0
    for name, slots in cands.items():
        if name not in spec["fields"]:  # e.g. "_retired"
            continue
        for slot, cand in slots.items():
            current = spec["fields"][name]["descriptions"].setdefault(slot, {"text": None, "author": None})
            if cand.get("text") and (args.overwrite or not current["text"]):
                spec["fields"][name]["descriptions"][slot] = {"text": cand["text"], "author": cand["author"]}
                changed += 1
    FIELDS.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n")
    print(f"applied {changed} descriptions to {FIELDS.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3.5:4b")
    ap.add_argument("--url", default="http://localhost:11434")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--fields", nargs="*")
    ap.add_argument("--slots", nargs="*", choices=list(PERSONAS))
    ap.add_argument("--batch-prompt", action="store_true")
    ap.add_argument("--persona", default="hr_ops", choices=[p for p, _ in PERSONAS.values()])
    ap.add_argument("--import", dest="import_file")
    ap.add_argument("--slot", choices=list(PERSONAS) + ["d5", "d6"])  # d5+: extra imported wordings
    ap.add_argument("--author")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.batch_prompt:
        batch_prompt(args)
    elif args.import_file:
        if not (args.slot and args.author):
            ap.error("--import needs --slot and --author")
        import_reply(args)
    elif args.apply:
        apply(args)
    else:
        generate(args)


if __name__ == "__main__":
    main()
