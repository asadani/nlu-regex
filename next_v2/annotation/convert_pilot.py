"""Convert the 30-family offer-letter pilot into the annotation format, as the dev split.

The pilot labelled only employer and recruiter; the pilot's "recruiter" is written as the
release field "recruitment_agency" (every pilot recruiter is an external search firm).
Every other field is labelled from the
letter text: all 90 letters say "within seven days" for acceptance (a relative deadline,
labelled present per GUIDE.md 5.5); nothing else in the release field set occurs, so those
fields are absent. Evidence is the line containing the value; pilot letters put one clause
per line.

The original pilot file, caches and scorer are left untouched.

Usage (from this folder):
    python3 convert_pilot.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "pilot" / "offer_letters.jsonl"
OUT = HERE / "data"
DEADLINE = "within seven days"
RENAME = {"employer": "employer", "recruiter": "recruitment_agency"}  # pilot role -> release field


def line_span(text, start, end):
    lo = text.rfind("\n", 0, start) + 1
    hi = text.find("\n", end)
    return {"start": lo, "end": len(text) if hi == -1 else hi}


def present(text, start, end, notes=""):
    return {"status": "present",
            "values": [{"text": text[start:end], "start": start, "end": end}],
            "evidence": [line_span(text, start, end)],
            "notes": notes}


def main():
    fields = json.loads((HERE / "fields.json").read_text())["fields"]
    rows = [json.loads(line) for line in PILOT.read_text().splitlines() if line.strip()]
    records, families = [], {}
    for row in rows:
        num = int(row["id"].split("-")[0][2:])
        fid = f"OLD-{num:03d}"
        text = row["text"]
        out = {name: {"status": "absent", "values": [], "evidence": []} for name in fields}
        for role in ("employer", "recruiter"):
            for gold in row["gold"][role]:
                assert text[gold["start"]:gold["end"]] == gold["text"]
                out[RENAME[role]] = present(text, gold["start"], gold["end"])
        assert text.count(DEADLINE) == 1, row["id"]
        s = text.index(DEADLINE)
        out["acceptance_deadline"] = present(text, s, s + len(DEADLINE), notes="relative")
        records.append({"doc_id": f"{fid}-{row['variant']}", "family_id": fid, "variant": row["variant"],
                        "source_doc_id": row["id"], "text": text, "fields": out})
        if row["variant"] == "absent":
            gone = next(r for r in ("employer", "recruiter") if not row["gold"][r])
            base = next(x for x in rows if x["id"] == row["id"].replace("-absent", "-base"))
            duplicate = any(base["text"].count(base["gold"][r][0]["text"]) > 1 for r in ("employer", "recruiter"))
            families[fid] = {
                "family_id": fid, "split": "dev", "length_bucket": "short",
                "author_id": "agent-pilot", "issuer_template": "PILOT-T1", "source_kind": "synthetic",
                "legacy": True,
                "contrasts": {"organisation": {"absent_member": RENAME[gone], "placement": "legacy",
                                               "wording": "explicit", "duplicate": duplicate}},
            }
    OUT.mkdir(exist_ok=True)
    (OUT / "dev_pilot.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    manifest = {"schema_version": "0.1-draft", "split": "dev",
                "note": "Converted from next_v2/pilot. Legacy: one template, organisation pair only, "
                        "absent role correlated with copy-line placement, former holder appears twice "
                        "in 20 of 30 absent variants.",
                "families": [families[k] for k in sorted(families)]}
    (OUT / "dev_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {len(records)} records, {len(families)} families to {OUT}")


if __name__ == "__main__":
    main()
