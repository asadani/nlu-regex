"""Real-text slice (GUIDE.md decision 4): public executive offer letters filed with the SEC.

Selection (fixed before any system was run):
- EDGAR full-text search, query "offer letter" "sign-on bonus", form 8-K, exhibits EX-10.*;
- most recent first; one letter per company; filed 2017 or later;
- kept only if the exhibit is a letter offering employment to a named individual (not an amendment,
  separation, retention or consulting agreement) and is under 4,000 words;
- the first 20 that pass.

Labels: all 13 offer-letter fields, present or absent, in edgar_labels.json as (value, a short
quote around the role-bearing occurrence); this script turns them into offsets. Unedited text, no
swap or absent variants: the slice tests real wording and length, not role contrasts.

SEC asks automated clients to identify themselves; we send a generic research User-Agent and
stay well under its 10 requests/second limit.

    ~/.venvs/nlu-regex/bin/python edgar_prep.py search      # -> data/edgar_raw/candidates.json
    ~/.venvs/nlu-regex/bin/python edgar_prep.py fetch       # -> data/edgar_raw/*.htm, *.txt
    ~/.venvs/nlu-regex/bin/python edgar_prep.py build       # -> data/edgar.jsonl (needs edgar_labels.json)
    ~/.venvs/nlu-regex/bin/python edgar_prep.py review      # -> edgar_review/review.html, labels pre-filled
    ~/.venvs/nlu-regex/bin/python edgar_prep.py apply labels-XX.json   # write a reviewed file back into edgar_labels.json

The review page is the second-annotator page (annotation/second_annotator) with these letters and the
current labels filled in; correct what is wrong and download the file.
"""
import html
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "data" / "edgar_raw"
LABELS = HERE / "edgar_labels.json"
UA = "role-contrast-bench research contact@example.com"
QUERY = '"offer letter" "sign-on bonus"'
FIELDS = ["employer", "recruitment_agency", "hiring_manager", "signatory", "acceptance_deadline", "document_deadline",
          "joining_bonus", "relocation_allowance", "candidate", "start_date", "base_salary", "annual_ctc", "work_location"]


def get(url, tries=6):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "identity"})
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            time.sleep(0.5)
            return data
        except urllib.error.HTTPError as e:  # the full-text search endpoint returns sporadic 500s
            if e.code < 500 or i == tries - 1:
                raise
            time.sleep(3 * (i + 1))


def search():
    RAW.mkdir(parents=True, exist_ok=True)
    hits = {}
    q = urllib.parse.quote(QUERY)
    # first page only (100 hits): paging with from= returns persistent 500s from the search endpoint
    for start in (0,):
        d = json.loads(get(f"https://efts.sec.gov/LATEST/search-index?q={q}&forms=8-K&from={start}"))
        for x in d.get("hits", {}).get("hits", []):
            s = x["_source"]
            if s.get("file_type", "").startswith("EX-10"):
                adsh, fname = x["_id"].split(":", 1)
                hits[x["_id"]] = {"adsh": adsh, "file": fname, "cik": s["ciks"][0].lstrip("0"), "company": s["display_names"][0],
                                  "file_date": s["file_date"], "exhibit": s["file_type"], "description": s.get("file_description") or ""}
    rows = sorted(hits.values(), key=lambda r: r["file_date"], reverse=True)
    (RAW / "candidates.json").write_text(json.dumps({"query": QUERY, "form": "8-K", "retrieved": time.strftime("%Y-%m-%d"),
                                                     "hits": rows}, indent=1) + "\n")
    print(len(rows), "EX-10 hits")


class Text(HTMLParser):
    BLOCK = {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table", "center", "title"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip += 1
        elif tag in self.BLOCK:
            self.out.append("\n")
        elif tag in ("td", "th"):
            self.out.append("  ")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.skip -= 1
        elif tag in self.BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.out.append(re.sub(r"\s+", " ", data))  # source line breaks are spaces in HTML


def to_text(raw):
    raw = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
    # EDGAR wraps each exhibit in SGML header lines (<TYPE>, <SEQUENCE>, <FILENAME>, <DESCRIPTION>) and a <title>
    raw = re.sub(r"(?im)^<(TYPE|SEQUENCE|FILENAME|DESCRIPTION)>.*$", "", raw)
    raw = re.sub(r"(?is)<title>.*?</title>", "", raw)
    p = Text()
    p.feed(raw)
    t = html.unescape("".join(p.out)).replace("\xa0", " ").replace("​", "")
    lines = [re.sub(r"[ \t]+", " ", l).strip() for l in t.split("\n")]
    t = "\n".join(lines)
    t = re.sub(r"\n{3,}", "\n\n", t).strip()
    return t + "\n"


def fetch(limit=40):
    rows = json.loads((RAW / "candidates.json").read_text())["hits"]
    seen = set()
    for r in rows:
        if r["file_date"] < "2017" or r["cik"] in seen:
            continue
        seen.add(r["cik"])
        stem = f"{r['adsh']}_{r['file'].rsplit('.', 1)[0]}"
        htm = RAW / f"{stem}.htm"
        if not htm.exists():
            url = f"https://www.sec.gov/Archives/edgar/data/{r['cik']}/{r['adsh'].replace('-', '')}/{r['file']}"
            htm.write_bytes(get(url))
        (RAW / f"{stem}.txt").write_text(to_text(htm.read_bytes()))
        if len(seen) >= limit:
            break
    print(len(seen), "fetched")


def locate(text, value, quote):
    """Offset of `value` inside the first occurrence of `quote` (both must match the text exactly)."""
    q = text.find(quote)
    assert q >= 0, f"quote not found: {quote!r}"
    assert text.find(quote, q + 1) == -1, f"quote not unique: {quote!r}"
    v = quote.find(value)
    assert v >= 0, f"value {value!r} not in quote {quote!r}"
    return q + v, q + v + len(value), (q, q + len(quote))


def build():
    spec = json.loads(LABELS.read_text())
    out, errors = [], []
    for d in spec["docs"]:
        text = (RAW / f"{d['stem']}.txt").read_text()
        fields = {}
        for f in FIELDS:
            lab = d["fields"].get(f)
            if not lab:
                fields[f] = {"status": "absent", "values": [], "evidence": [], "notes": ""}
                continue
            if "ambiguous" in lab:  # excluded from scoring (score.py skips ambiguous fields)
                fields[f] = {"status": "ambiguous", "values": [], "evidence": [], "notes": lab["ambiguous"]}
                continue
            try:
                s, e, ev = locate(text, lab["value"], lab["quote"])
            except AssertionError as err:
                errors.append(f"{d['doc_id']} {f}: {err}")
                continue
            fields[f] = {"status": "present", "values": [{"text": text[s:e], "start": s, "end": e}],
                         "evidence": [{"start": ev[0], "end": ev[1]}], "notes": lab.get("note", "")}
        out.append({"doc_id": d["doc_id"], "family_id": d["doc_id"], "variant": "real", "text": text, "fields": fields,
                    "source": {k: d[k] for k in ("company", "url", "file_date")}})
    assert not errors, "\n".join(errors)
    (HERE / "data" / "edgar.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    man = {"split": "edgar", "note": "real letters: no contrast cells", "families": [
        {"family_id": r["doc_id"], "split": "edgar", "source_kind": "real_text", "contrasts": {},
         "length_bucket": "short" if len(r["text"].split()) < 150 else "medium" if len(r["text"].split()) < 600 else "long"}
        for r in out]}
    (HERE / "data" / "edgar_manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    st = [v["status"] for r in out for v in r["fields"].values()]
    print(f"{len(out)} letters, {st.count('present')} present, {st.count('absent')} absent, {st.count('ambiguous')} ambiguous")


def review():
    recs = [json.loads(l) for l in (HERE / "data" / "edgar.jsonl").read_text().splitlines() if l.strip()]
    spec = json.loads((HERE.parent / "annotation" / "fields.json").read_text())
    fields = [{"name": k, "type": v["type"], "definition": v["descriptions"]["d1"]["text"], "notes": v["annotator_notes"]}
              for k, v in spec["fields"].items()]
    labels = {}
    for r in recs:
        labels[r["doc_id"]] = {}
        for f, x in r["fields"].items():
            if x["status"] == "present":
                v = x["values"][0]
                labels[r["doc_id"]][f] = {"status": "present", "start": v["start"], "end": v["end"], "text": v["text"], "note": x["notes"]}
            else:
                labels[r["doc_id"]][f] = {"status": x["status"], "start": -1, "end": -1, "text": "", "note": x["notes"]}
    page = (HERE.parent / "annotation" / "second_annotator" / "annotate_template.html").read_text()
    data = json.dumps({"fields": fields, "letters": [{"id": r["doc_id"], "text": r["text"]} for r in recs]}, ensure_ascii=False)
    init = json.dumps({"annotator": "", "labels": labels}, ensure_ascii=False)
    data, init = data.replace("</", "<\\/"), init.replace("</", "<\\/")
    for a, b in (("/*__DATA__*/null", data),
                 ('/*__KEY__*/"role-contrast-second-annotator-v1"', '"role-contrast-edgar-review-v1"'),
                 ('let state = { annotator: "", labels: {} };', "let state = " + init + ";"),
                 ("<title>Offer-letter labelling</title>", "<title>EDGAR label review</title>"),
                 ("<h1>Offer-letter labelling</h1>", "<h1>EDGAR label review</h1>")):
        assert page.count(a) == 1, a
        page = page.replace(a, b)
    out = HERE / "edgar_review"
    out.mkdir(exist_ok=True)
    (out / "review.html").write_text(page)
    print(out / "review.html")


def quote_for(text, s, e):
    """Shortest whitespace-snapped context around [s, e) that occurs once in text."""
    for pad in (40, 80, 160, 320, 10_000):
        lo, hi = max(0, s - pad), min(len(text), e + pad)
        while 0 < lo < s and not text[lo - 1].isspace():
            lo += 1
        while e < hi < len(text) and not text[hi].isspace():
            hi -= 1
        q = text[lo:hi]
        if text.count(q) == 1:
            return q
    raise ValueError("no unique quote")


def apply(path):
    rev = json.loads(Path(path).read_text())
    spec = json.loads(LABELS.read_text())
    recs = {r["doc_id"]: r for r in map(json.loads, (HERE / "data" / "edgar.jsonl").read_text().splitlines())}
    changed = 0
    for d in spec["docs"]:
        text = recs[d["doc_id"]]["text"]
        for f in FIELDS:
            new = rev["labels"].get(d["doc_id"], {}).get(f)
            if not new or not new.get("status"):
                continue
            old = recs[d["doc_id"]]["fields"][f]
            ov = old["values"][0] if old["values"] else {}
            same = new["status"] == old["status"] and (new["status"] != "present" or (new["start"], new["end"]) == (ov["start"], ov["end"]))
            if same:
                continue
            changed += 1
            note = new.get("note", "")
            if new["status"] == "absent":
                d["fields"].pop(f, None)
            elif new["status"] == "ambiguous":
                d["fields"][f] = {"ambiguous": note or "marked ambiguous in review"}
            else:
                d["fields"][f] = {"value": text[new["start"]:new["end"]], "quote": quote_for(text, new["start"], new["end"]),
                                  **({"note": note} if note else {})}
    spec["reviewed_by"] = rev.get("annotator", "")
    LABELS.write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
    print(f"{changed} labels changed by {spec['reviewed_by']}; rebuild with: edgar_prep.py build")


if __name__ == "__main__":
    if sys.argv[1] == "apply":
        apply(sys.argv[2])
        sys.exit()
    {"search": search, "fetch": fetch, "build": build, "review": review}[sys.argv[1]]()
