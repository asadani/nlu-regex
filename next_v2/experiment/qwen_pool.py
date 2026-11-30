"""Build template pool G2 for the synthetic test split with a local Qwen model (Ollama).

Every sentence, table label, sign-off, distractor mention and policy paragraph in G2 is
written by Qwen, so the test letters share no wording with the hand-written G1 pool used for
calibration and training. Raw output goes to pools/g2_raw.json; the reviewed pool used for
generation is pools/g2.json (see review notes inside it).

Usage (from next_v2/experiment):
    python3 qwen_pool.py            # ~300 short generations, a few minutes on CPU
"""
import json
import re
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL, URL = "qwen3.5:4b", "http://localhost:11434"
SYSTEM = ("You write text for realistic job offer letters from Indian and international companies. "
          "Never use real or invented personal names, company names, numbers or dates unless told to. "
          "Reply with the requested text only, no quotes, no explanations.")


def ask(prompt, seed, temperature=0.9):
    body = json.dumps({"model": MODEL, "system": SYSTEM, "prompt": prompt, "stream": False, "think": False,
                       "options": {"temperature": temperature, "seed": seed}}).encode()
    req = urllib.request.Request(f"{URL}/api/generate", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())["response"].strip().strip('"“”').strip()


def ok_template(text, placeholders, allow_digits=False, max_words=None, oneline=True):
    found = re.findall(r"\{(\w+)\}", text)
    if sorted(found) != sorted(placeholders):
        return False
    if "{" in re.sub(r"\{\w+\}", "", text) or "}" in re.sub(r"\{\w+\}", "", text):
        return False
    if not allow_digits and re.search(r"\d", text):
        return False
    if oneline and "\n" in text.strip():
        return False
    if max_words and len(text.split()) > max_words:
        return False
    return True


def collect(prompt, placeholders, n, seed0, **kw):
    out, seed = [], seed0
    while len(out) < n and seed < seed0 + n * 6:
        t = ask(prompt, seed)
        seed += 1
        if ok_template(t, placeholders, **kw) and t not in out:
            out.append(t)
    return out


P_SENT = ("Write one sentence for an offer letter, addressed to the candidate as 'you', that {what}. "
          "Write the placeholder {ph} exactly once where the {kind} goes, keeping the braces. {extra}"
          "At most {maxw} words.")
P_ROW = ("Write one short line for a table or list in an offer letter: a label, a colon, then the placeholder {ph}. "
         "The label must say that this is the {meaning}. Example shape: 'Some label: {ph}'. Use a different label from 'Example'.")

ROLES = {
    "employer": ("organisation name", "{employer}",
                 "states that the organisation {employer} is the company that will employ the candidate",
                 None, "the employer"),
    "recruitment_agency": ("organisation name", "{recruitment_agency}",
                           "states that {recruitment_agency} is the external recruitment agency or search firm that found or put forward the candidate",
                           "makes it clear only from context, without the words 'recruitment', 'recruiter', 'agency' or 'sourced', that {recruitment_agency} is an outside firm that introduced the candidate (for example its fee, or its consultant)",
                           "the recruitment agency"),
    "hiring_manager": ("person's name", "{hiring_manager}",
                       "states that the candidate will report to {hiring_manager}, using the words 'report to' or 'reporting manager'",
                       "makes it clear only from context, without the words 'report', 'reporting' or 'manager', that {hiring_manager} will direct and review the candidate's work",
                       "the reporting manager"),
    "acceptance_deadline": ("date", "{acceptance_deadline}",
                            "states the last date, {acceptance_deadline}, by which the candidate must accept the offer",
                            "makes it clear only from context, without the words 'accept', 'acceptance' or 'deadline', that the offer stops being available after {acceptance_deadline} unless the candidate replies with a signed copy",
                            "the last date to accept the offer"),
    "document_deadline": ("date", "{document_deadline}",
                          "states the deadline, {document_deadline}, for submitting documents for background verification",
                          "makes it clear only from context, without the words 'deadline' or 'submit', that certificates and identity papers must reach the verification team by {document_deadline}",
                          "the deadline for submitting documents"),
    "joining_bonus": ("amount", "{joining_bonus}",
                      "states that the candidate will receive a joining bonus of {joining_bonus}",
                      "makes it clear only from context, without the word 'bonus', that {joining_bonus} is a one-time payment for joining",
                      "the joining bonus"),
    "relocation_allowance": ("amount", "{relocation_allowance}",
                             "states that the candidate will receive a relocation allowance of {relocation_allowance}",
                             "makes it clear only from context, without the words 'relocation' or 'allowance', that moving costs to the new city will be covered up to {relocation_allowance}",
                             "the relocation allowance"),
}

NEUTRAL = {
    "organisation": ("{hold}", "organisation name", "names {hold} as the company that does background verification, medical tests, or travel bookings (not the employer and not a recruitment agency)"),
    "person": ("{hold}", "person's name", "names {hold} as a contact in IT, payroll or People Operations for practical questions (not the candidate's manager and not someone who signs the letter)"),
    "date": ("{hold}", "date", "mentions {hold} as an office holiday or a payroll cut-off date"),
    "amount": ("{hold}", "amount", "mentions {hold} as a laptop, learning or phone allowance (not a joining bonus and not relocation support)"),
}
PLACEMENT_HINT = {"header": "a short line for the top of the letter, under the letterhead, at most 8 words",
                  "body": "a sentence in the body of the letter, at most 20 words",
                  "list_or_table": "a short 'Label: value' line for a list, at most 8 words",
                  "closing": "a line after the signature, such as a 'cc:' or 'P.S.' line, at most 14 words"}

FILLER_TOPICS = ["probation period", "notice period after confirmation", "paid leave entitlement", "group medical insurance (mention the insurer as {insurer})",
                 "confidentiality", "ownership of work and intellectual property", "working hours and overtime", "background verification consequences",
                 "non-solicitation after leaving", "code of conduct and policies", "monthly salary payment and tax deductions", "transfers to other locations",
                 "hybrid work arrangement", "annual performance review", "entire agreement clause", "governing law and jurisdiction",
                 "no outside employment", "return of company property on exit", "data privacy of employee records", "travel and expense policy"]


def main():
    pool = {"_about": "Generator G2: every template written by qwen3.5:4b via Ollama (qwen_pool.py, 2026-11-29). Used for the synthetic_test split only.",
            "role": {}, "neutral": {}, "absent_filler": {}, "unpaired": {}}
    seed = 1000
    for role, (kind, ph, explicit, implicit, meaning) in ROLES.items():
        r = {"explicit": {}, "implicit": {}}
        r["explicit"]["body"] = collect(P_SENT.format(what=explicit, ph=ph, kind=kind, extra="", maxw=22), [role], 7, seed, max_words=26); seed += 100
        r["explicit"]["body"] += collect(P_SENT.format(what=explicit, ph=ph, kind=kind, extra="Keep it brief. ", maxw=12), [role], 3, seed, max_words=15); seed += 100
        r["explicit"]["list"] = collect(P_ROW.format(ph=ph, meaning=meaning), [role], 4, seed, max_words=8); seed += 100
        if implicit:
            r["implicit"]["body"] = collect(P_SENT.format(what=implicit, ph=ph, kind=kind, extra="", maxw=22), [role], 7, seed, max_words=26); seed += 100
            r["implicit"]["body"] += collect(P_SENT.format(what=implicit, ph=ph, kind=kind, extra="Keep it brief. ", maxw=12), [role], 3, seed, max_words=15); seed += 100
        pool["role"][role] = r
        print(role, {k: {s: len(v) for s, v in d.items()} for k, d in r.items()}, flush=True)
    # employer implicit: letterhead + first-person offer without naming the company
    pool["role"]["employer"]["implicit"] = {
        "letterhead": ["{employer}"] + [f"{{employer}}\n{x}" for x in collect(
            "Write one short line printed under a company name on a letterhead, such as a department or office name. No names, numbers or addresses. At most 5 words.", [], 4, seed, max_words=5)],
        "offer": collect("Write one opening sentence of an offer letter in which 'we' offer 'you' a job as {title}. Do not name the company. At most 20 words.", ["title"], 6, seed + 50)}
    seed += 200
    # signatory: explicit statement line, implicit sign-off block
    pool["role"]["signatory"] = {
        "explicit": {"closing": collect("Write one line for the end of an offer letter stating that the letter is signed by {signatory}, whose job title is {stitle}, as the authorised signatory. At most 16 words.", ["signatory", "stitle"], 5, seed)},
        "implicit": {"closing": [f"{c},\n\n{{signatory}}\n{{stitle}}" for c in collect("Write a polite closing phrase for a formal letter, such as a sign-off before a name. Two to four words, no punctuation at the end.", [], 5, seed + 50, max_words=4)]}}
    seed += 200
    for kind, (ph, what, func) in NEUTRAL.items():
        pool["neutral"][kind] = {}
        for placement, hint in PLACEMENT_HINT.items():
            maxw = int(re.search(r"at most (\d+)", hint).group(1))
            pool["neutral"][kind][placement] = collect(
                f"Write {hint}, for an offer letter, that {func}. Write the placeholder {ph} exactly once where the {what} goes, keeping the braces.",
                ["hold"], 3, seed, max_words=maxw)
            seed += 50
    for role, what in [("hiring_manager", "says the candidate's reporting line or team lead will be confirmed later, without naming anyone"),
                       ("acceptance_deadline", "asks the candidate to return a signed copy soon, without giving a date"),
                       ("document_deadline", "says the HR team will tell the candidate which documents are needed for verification, without giving a date")]:
        pool["absent_filler"][role] = [""] + collect(f"Write one sentence for an offer letter that {what}. At most 18 words.", [], 2, seed); seed += 50
    pool["absent_filler"]["signatory"] = [f"{c},\n\n{t}" for c, t in zip(
        collect("Write a polite closing phrase for a formal letter. Two to four words, no punctuation at the end.", [], 3, seed + 7, max_words=4),
        collect("Write the name of an HR department or team as it would appear under a letter's sign-off, without any person's name. At most 4 words.", [], 3, seed + 20, max_words=4))]
    seed += 50
    for role in ("employer", "recruitment_agency", "joining_bonus", "relocation_allowance"):
        pool["absent_filler"][role] = [""]
    u = pool["unpaired"]
    u["candidate"] = ["Dear {candidate},"] + collect("Write a formal greeting line addressing the candidate {candidate}, ending with a comma. At most 4 words.", ["candidate"], 2, seed, max_words=4)
    u["start_date"] = collect("Write one sentence for an offer letter that tells the candidate their first working day is {start_date}. At most 16 words.", ["start_date"], 3, seed + 10)
    u["start_date_list"] = collect("Write one short 'Label: {start_date}' line for an offer letter giving the date of joining.", ["start_date"], 2, seed + 20, max_words=6)
    u["work_location"] = collect("Write one sentence for an offer letter saying the candidate will work at the office in {work_location}. At most 14 words.", ["work_location"], 3, seed + 30)
    u["base_salary"] = collect("Write one sentence for an offer letter giving the candidate's fixed base salary as {base_salary} per year. At most 16 words.", ["base_salary"], 3, seed + 40)
    u["base_salary_list"] = collect("Write one short 'Label: {base_salary} per annum' line for an offer letter giving the fixed base salary.", ["base_salary"], 2, seed + 50, max_words=7)
    u["annual_ctc"] = collect("Write one sentence for an offer letter giving the candidate's total annual cost to company (CTC) as {annual_ctc}. At most 16 words.", ["annual_ctc"], 3, seed + 60)
    u["annual_ctc_list"] = collect("Write one short 'Label: {annual_ctc}' line for an offer letter giving the total annual cost to company.", ["annual_ctc"], 2, seed + 70, max_words=7)
    seed += 100
    pool["headers"] = collect("Write a title line for the top of an offer letter, in capitals or title case. At most 5 words.", [], 4, seed, max_words=5)
    pool["ref_lines"] = ["Ref: {ref}\nDate: {letter_date}", "Date: {letter_date}\nReference: {ref}", "{letter_date}"]
    pool["list_headings"] = {"terms": collect("Write a heading for a list summarising the main terms of a job offer. At most 4 words.", [], 3, seed + 10, max_words=4),
                             "comp": collect("Write a heading for the salary and pay section of an offer letter. At most 3 words.", [], 3, seed + 20, max_words=3),
                             "onboarding": collect("Write a heading for a checklist of things to do before the first day of a new job. At most 4 words.", [], 3, seed + 30, max_words=4)}
    pool["onboarding_items"] = collect("Write one short checklist item, starting with a verb, for something a new employee must do before joining. No names or numbers. At most 10 words.", [], 6, seed + 40, max_words=10)
    pool["intro_neutral"] = collect("Write one opening sentence of an offer letter in which 'we' offer 'you' the role of {title} in the {team} team. Do not name the company. At most 20 words.", ["title", "team"], 4, seed + 60)
    pool["inhouse"] = collect("Write one sentence for an offer letter saying {inhouse} from the company's own talent acquisition team arranged the candidate's interviews. At most 18 words.", ["inhouse"], 3, seed + 70)
    pool["accept_block"] = ["I accept this offer.\n\nSignature: ____________\nDate: ____________", "Candidate acceptance\nSigned: ____________"]
    seed += 100
    fillers = []
    for i, topic in enumerate(FILLER_TOPICS):
        ph = ["insurer"] if "{insurer}" in topic else []
        t = collect(f"Write one paragraph of 45 to 80 words for an offer letter about {topic}. Refer to the employer only as 'the Company'. "
                    "No names, no digits (write numbers in words).", ph, 1, seed + i * 10, max_words=110)
        fillers += t
    pool["fillers"] = fillers
    (HERE / "pools" / "g2_raw.json").write_text(json.dumps(pool, indent=2, ensure_ascii=False) + "\n")
    print("fillers", len(fillers), "written pools/g2_raw.json")


if __name__ == "__main__":
    main()
