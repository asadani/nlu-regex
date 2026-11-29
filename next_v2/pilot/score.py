"""Score cached native spans and single-valued field decisions, without inference."""
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ROLES = ("employer", "recruiter")


def read_rows(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    result = {row["id"]: row for row in rows}
    assert len(result) == len(rows) == 90
    return result


def score(engine):
    data = ROOT / "offer_letters.jsonl"
    gold = read_rows(data)
    outputs = ROOT / "outputs"
    meta = json.loads((outputs / f"{engine}.meta.json").read_text())
    assert hashlib.sha256(data.read_bytes()).hexdigest() == meta["dataset_sha256"]
    cache = read_rows(outputs / f"{engine}.jsonl")
    assert gold.keys() == cache.keys()
    totals = Counter()
    stats = {r: Counter() for r in ROLES}
    answers = {}
    grounded = {}
    for key, doc in gold.items():
        raw = cache[key]["raw"]
        for role in ROLES:
            items = raw["entities"].get(role, []) if engine == "gliner" else [p for p in raw if p["label"] == role]
            truth = doc["gold"][role]
            text = doc["text"]
            for p in items + truth:
                assert text[p["start"]:p["end"]] == p["text"]
            spans = {(p["start"], p["end"]) for p in items}
            target = {(p["start"], p["end"]) for p in truth}
            stats[role].update(tp=len(spans & target), fp=len(spans - target), fn=len(target - spans))
            # Both roles are single-valued. Use released confidence, then earliest offset for a tie.
            best = min(items, key=lambda p: (-p.get("confidence", p.get("score", 0)), p["start"])) if items else None
            correct = bool(best and truth and best["text"] == truth[0]["text"])
            answers[key, role] = correct
            if not truth:
                totals.update(absent=1, absent_fp=int(bool(items)))
                continue
            totals.update(present=1, value_correct=int(correct))
            if text.count(truth[0]["text"]) < 2:
                continue
            totals["duplicate_present"] += 1
            if correct:
                native = (best["start"], best["end"]) in target
                grounded[(key, role)] = native
                first = text.index(best["text"]) == truth[0]["start"]
                totals.update(duplicate_correct_value=1, native_correct=int(native), first_correct=int(first),
                              gained=int(native and not first), lost=int(first and not native))
    pairs = {}
    both_roles = 0
    for role in ROLES:
        pairs[role] = sum(answers[k,role] and answers[k.replace("-base","-swap"),role]
                          for k in gold if k.endswith("-base"))
    for k in gold:
        if k.endswith("-base"):
            both_roles += all(answers[v,r] for v in (k,k.replace("-base","-swap")) for r in ROLES)
    f1 = {r: 2*s["tp"]/(2*s["tp"]+s["fp"]+s["fn"]) for r,s in stats.items()}
    return dict(parameters=meta["parameters"], counts=dict(totals), exact_span_counts=stats,
                span_f1=f1, macro_span_f1=statistics.mean(f1.values()), pairs_by_role=pairs,
                both_roles_correct_on_both_letters=both_roles,
                median_seconds=statistics.median(cache[k]["seconds"] for k in cache)), grounded


if __name__ == "__main__":
    results = {}
    grounded = {}
    for engine in ("gliner", "calon"):
        results[engine], grounded[engine] = score(engine)
    common = grounded["gliner"].keys() & grounded["calon"].keys()
    for engine in results:
        results[engine]["matched_duplicate_queries"] = len(common)
        results[engine]["matched_correct_citations"] = sum(grounded[engine][q] for q in common)
    print(json.dumps(results, indent=2))
