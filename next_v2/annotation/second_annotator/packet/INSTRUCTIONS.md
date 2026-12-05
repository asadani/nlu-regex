# Labelling 50 offer letters: instructions

Thank you for helping. You will read 50 offer letters and, for each one, mark 13 pieces of information, or say that the letter does not state them. This measures how often two careful people agree on the labels used in a research benchmark. The letters total about 27,000 words; expect 4 to 6 hours, and you can stop and resume at any time.

All the letters are synthetic: every company, person and amount is made up.

## What you need

- `annotate.html`: open it in Chrome, Firefox, Safari or Edge. It needs no internet connection and installs nothing.
- This file.

## How to label

1. Open `annotate.html` and type your name or initials at the top.
2. Read the whole letter first. Many letters contain look-alikes on purpose, such as two companies, two people, two dates or two amounts with different roles.
3. For each of the 13 fields on the right:
   - **The letter states it:** select the value in the letter with your mouse, then click **Use selection** on that field. The value is highlighted and numbered in the letter.
   - **The letter does not state it:** click **Absent**. Use this even when a plausible candidate appears but the letter does not give it this role.
   - **You cannot decide:** click **Ambiguous** and write one line in the note saying why. Use this sparingly, for example when the letter contradicts itself.
4. Move to the next letter with the list on the left. The counter shows how many fields are done for each letter.
5. When you finish, or whenever you stop, click **Download labels** and keep the file. The page also saves your work in the browser, but the downloaded file is the safe copy. To resume on another computer or browser, use **Load saved file**.
6. Send the `labels-<your initials>.json` file back.

Please label on your own: do not discuss letters with anyone else, and do not look up the benchmark online. Its published labels are what your labels are compared with.

## The 13 fields

The page shows each field's definition. **Annotator notes** under each field give the finer rules. In brief:

| Field | What it is | Not this |
|---|---|---|
| `employer` | The organisation that will employ the candidate | The recruitment agency, a client site, a parent group, a previous employer |
| `recruitment_agency` | An external agency that sourced or placed the candidate | The company's own talent-acquisition team or in-house recruiter |
| `hiring_manager` | The person the candidate will report to | The person who signs the letter, unless the letter says they are also the manager |
| `signatory` | The person who signs the letter for the employer | The hiring manager, people in CC lines |
| `acceptance_deadline` | The date by which the candidate must accept the offer | The date documents are due, the start date |
| `document_deadline` | The date by which the candidate must submit documents | The acceptance deadline |
| `joining_bonus` | A one-time bonus for joining | A relocation allowance, recurring allowances |
| `relocation_allowance` | Money for moving or relocation | A joining bonus |
| `candidate` | The person receiving the offer | |
| `start_date` | The first working day | The letter date, deadlines |
| `base_salary` | Fixed base salary | Total CTC, bonuses |
| `annual_ctc` | Total annual cost to company | Base salary |
| `work_location` | The city or office where the candidate will work | Head-office addresses that are not the place of work |

## What to select

Select the shortest stretch that is the value itself:

| Type | Include | Leave out |
|---|---|---|
| Organisation | The full name as written where the role is stated, including "Private Limited", "Ltd." etc. if written there | A leading "the", trailing punctuation |
| Person | The name as written, with initials | "Mr.", "Dr.", job titles |
| Date | The full date as written ("July 19, 2027") | "on", "by", "no later than" |
| Amount | Currency symbol or code, number and scale word ("₹80,000", "INR 18 lakh") | "per annum", "up to", explanations |
| Location | City or office name as written | A street address, unless that is the only form given |

- **Which occurrence:** if a value appears more than once, select it in the sentence, table row or signature block that gives it the role. For example, select the employer's name in "We engaged X to facilitate your hiring" for the agency, not in a CC line.
- **Defined names:** if the letter says "Northwind Analytics Pvt. Ltd. (the 'Company')" and later "the Company will employ you", select the full name where it is defined, not "the Company".
- **Letterhead:** a company name in the letterhead counts as the employer if the letter then makes the offer in the first person ("We are pleased to offer you"). A letterhead alone does not.
- **Agency as employer of record:** if a staffing agency is the legal employer, it is the `employer`; label `recruitment_agency` only if a separate agency sourced the candidate.
- **"For and on behalf of X":** the person who signs is the `signatory`.
- **Conditional amounts** ("a joining bonus of ₹1,50,000, subject to six months' service"): still present; you may add "conditional" in the note.
- **Relative deadlines** ("within seven days"): present; select the relative expression as written.
- **Ranges** ("₹1,00,000–₹1,50,000"): select the whole range.

Some letters are near-copies of each other with roles changed or a field removed. Label each letter on its own; do not assume it matches one you have seen.

## Questions

If a rule here does not settle a case, choose **Ambiguous**, explain in the note and carry on. Those notes are used to improve the guide.
