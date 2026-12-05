"""Live dashboard for the P1/P3 LLM-baseline runs (read-only over outputs/).

    ./dashboard.sh            # http://127.0.0.1:8501, local only, Streamlit usage stats off

Reads what the runners already write, so it never touches a running job:
    outputs/llm_*.jsonl           one row per call (seconds, tokens, cost; "ts" on rows written after 2026-12-01 09:30)
    outputs/llm_local.log         queue log (current job, errors)
    outputs/openrouter_spend.jsonl
    run_llm_local.sh              the planned queue (model list)
Reference rows for the fine-tuned 142M verifiers come from the cached verifier outputs.
"""
import json
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
sys.path.insert(0, str(HERE))

DOCS = {"test": 96, "cuad_test": 102, "fcc_test": 74, "dev": 90}
SLOTS_FULL = ["d0", "d1", "d2", "d3", "d4", "d5", "d6"]
SPEND_STOP, SPEND_CAP = 4.0, 5.0
HOSTED = [("openrouter", "anthropic/claude-haiku-5.5")]

st.set_page_config(page_title="LLM baseline runs", layout="wide")


# ---------- plan ----------
def slug(backend, model):
    return backend + "-" + re.sub(r"[^A-Za-z0-9.]+", "-", model).strip("-")


def local_models():
    txt = (HERE / "run_llm_local.sh").read_text()
    loops = re.findall(r"^for m in ([^;]+); do", txt, flags=re.M)
    return loops[-1].split() if loops else []


def plan():
    jobs = []
    for backend, models in (("ollama", local_models()), ("openrouter", [m for _, m in HOSTED])):
        for m in models:
            for role in ("decide", "extract"):
                jobs.append(dict(backend=backend, model=m, role=role, split="test", n_slots=7))
            splits = ("cuad_test", "fcc_test", "dev") if backend == "ollama" else ("cuad_test", "fcc_test")
            for split in splits:
                for role in ("decide", "extract"):
                    jobs.append(dict(backend=backend, model=m, role=role, split=split, n_slots=1))
    for j in jobs:
        j["expected"] = DOCS[j["split"]] * j["n_slots"]
        j["file"] = OUT / f"llm_{slug(j['backend'], j['model'])}_{j['role']}_{j['split']}.jsonl"
    return jobs


def read_rows(path):
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # a row being written right now
    return rows


def queue_running():
    return subprocess.run(["pgrep", "-f", "run_llm_local.sh"], capture_output=True).returncode == 0


def log_errors():
    """{file name: error count} attributed to the job that was running when each error was logged."""
    log = OUT / "llm_local.log"
    errs, cur = {}, None
    if log.exists():
        for line in log.read_text().splitlines():
            m = re.match(r"(llm_\S+\.jsonl): \d+ calls to make", line)
            if m:
                cur = m.group(1)
            elif "error" in line and cur:
                errs[cur] = errs.get(cur, 0) + 1
    return errs


def job_table():
    jobs, errs, running = plan(), log_errors(), queue_running()
    newest = max((j["file"] for j in jobs if j["file"].exists()), key=lambda p: p.stat().st_mtime, default=None)
    # typical seconds per call by (role, split), from finished local work, for ETAs of jobs not yet started
    typical = {}
    for j in jobs:
        rows = [r for r in read_rows(j["file"]) if r.get("answers") is not None]
        j["done"] = len(rows)
        j["secs"] = [r["seconds"] for r in rows]
        j["ts"] = [r["ts"] for r in rows if "ts" in r]
        j["errors"] = errs.get(j["file"].name, 0)
        if j["backend"] == "ollama" and j["secs"]:
            typical.setdefault((j["role"], j["split"]), []).extend(j["secs"][-50:])
    seen_later = False
    for j in reversed(jobs):  # a job is "partial" if a later job in its queue has started
        j["later_started"] = seen_later
        if j["done"] and j["backend"] == "ollama":
            seen_later = True
    out = []
    for j in jobs:
        rem = max(0, j["expected"] - j["done"])
        recent = j["secs"][-20:]
        if len(j["ts"]) >= 5:
            span = j["ts"][-1] - j["ts"][-min(20, len(j["ts"]))]
            per_call = span / (min(20, len(j["ts"])) - 1) if span > 0 else statistics.mean(recent)
        elif recent:
            per_call = statistics.mean(recent)
        else:
            t = typical.get((j["role"], j["split"]))
            per_call = statistics.mean(t) if t else 8.0
        if j["done"] >= j["expected"]:
            status = "done"
        elif running and j["file"] == newest and j["backend"] == "ollama":
            status = "running"
        elif j["done"] and (j["later_started"] or j["backend"] == "openrouter"):
            status = "done (gaps)"
        else:
            status = "queued" if j["backend"] == "ollama" else "not run"
        out.append({"model": j["model"], "role": j["role"], "split": j["split"],
                    "descriptions": "all 7" if j["n_slots"] == 7 else "d1",
                    "done": j["done"], "expected": j["expected"], "progress": j["done"] / j["expected"],
                    "status": status, "errors": j["errors"],
                    "p50 s": round(statistics.median(j["secs"]), 1) if j["secs"] else None,
                    "p95 s": round(sorted(j["secs"])[int(0.95 * (len(j["secs"]) - 1))], 1) if j["secs"] else None,
                    "remaining min": round(rem * per_call / 60) if status in ("running", "queued") else 0,
                    "file": j["file"].name, "_secs": j["secs"], "_backend": j["backend"]})
    return out


# ---------- scoring (no bootstrap; cached by file mtime) ----------
@st.cache_resource
def scorers():
    import cuad_run
    import fcc_run
    import llm_baseline
    import score as offer_score
    return cuad_run, fcc_run, llm_baseline, offer_score


@st.cache_data(show_spinner=False)
def score_file(path, mtime):
    cuad_run, fcc_run, L, offer_score = scorers()
    preds, rows = L.preds_from(Path(path))
    slots = sorted({r["slot"] for r in rows})
    name = Path(path).stem
    split = next(s for s in ("fcc_test", "cuad_test", "test", "dev") if name.endswith("_" + s))
    if split == "fcc_test":
        s = fcc_run.evaluate(preds, split, 0.0, slots=slots)
    elif split == "cuad_test":
        s = cuad_run.evaluate(preds, split, 0.0, slots=slots)
    else:
        s = offer_score.evaluate(preds, split, slots=slots)
    return {"recall": s["recall"], "worst": s["worst_slot_recall"], "absent_fp": s["fp_rate"], "f1": s["f1"],
            "swap": f"{s['swap_both']}/{s['swap_n']}" if "swap_both" in s else "", "descriptions": len(slots)}


@st.cache_data(show_spinner="Scoring the fine-tuned verifiers (once)...")
def verifier_refs():
    cuad_run, fcc_run, L, offer_score = scorers()
    refs = []
    ft = json.loads((OUT / "final_tables.json").read_text())["test"]["verify:verify_trained-small_typed_calibration"]
    refs.append(dict(split="test", system="142M verifier (offer-trained), t=0.97", recall=ft["recall"], worst=ft["worst_slot_recall"],
                     absent_fp=ft["fp_rate"], f1=ft["f1"], swap=f"{ft['swap_both']}/{ft['swap_n']}", descriptions=7))
    # dev, d1 only, same frozen threshold
    rows = read_rows(OUT / "verify_trained-small_typed_dev.jsonl")
    if rows:
        best = cuad_run.top_preds(rows)
        preds = {k: v for k, v in best.items() if v["score"] >= 0.97}
        s = offer_score.evaluate(preds, "dev", slots=["d1"])
        refs.append(dict(split="dev", system="142M verifier (offer-trained), t=0.97", recall=s["recall"], worst=s["worst_slot_recall"],
                         absent_fp=s["fp_rate"], f1=s["f1"], swap=f"{s['swap_both']}/{s['swap_n']}", descriptions=1))
    cr = json.loads((OUT / "cuad_results.json").read_text())
    p = cuad_run.system_preds("trained-cuad", "cuad_test")
    for label, t in (("main", cr["points"]["trained-cuad"]["threshold"]), ("fp10", cr["fp10"]["trained-cuad"]["threshold"])):
        s = cuad_run.evaluate(p, "cuad_test", t, slots=["d1"])
        refs.append(dict(split="cuad_test", system=f"142M verifier (CUAD-trained), {label} t={t}", recall=s["recall"],
                         worst=s["worst_slot_recall"], absent_fp=s["fp_rate"], f1=s["f1"], swap="", descriptions=1))
    fr = OUT / "fcc_results.json"
    if fr.exists() and "trained-fcc" in json.loads(fr.read_text())["points"]:
        t = json.loads(fr.read_text())["points"]["trained-fcc"]["threshold"]
        s = fcc_run.evaluate(fcc_run.system_preds("trained-fcc", "fcc_test"), "fcc_test", t, slots=["d1"])
        refs.append(dict(split="fcc_test", system=f"142M verifier (FCC-trained), t={t}", recall=s["recall"], worst=s["worst_slot_recall"],
                         absent_fp=s["fp_rate"], f1=s["f1"], swap="", descriptions=1))
    return refs


# ---------- machine ----------
@st.cache_data(ttl=15, show_spinner=False)
def machine():
    a = subprocess.run(["pmset", "-g", "assertions"], capture_output=True, text=True).stdout
    b = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    mp = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True).stdout
    m = re.search(r"PreventSystemSleep\s+(\d)", a)
    free = re.search(r"free percentage:\s*(\d+)%", mp)
    try:
        with urllib.request.urlopen("http://localhost:11434/api/ps", timeout=3) as r:
            loaded = [f"{x['name']} ({x.get('size_vram', 0) / 1e9:.1f} GB)" for x in json.loads(r.read()).get("models", [])]
    except Exception:
        loaded = ["Ollama not reachable"]
    return {"awake_lock": bool(m and m.group(1) == "1"), "caffeinate": a.count("caffeinate command-line tool"),
            "ac": "AC Power" in b, "mem_free": int(free.group(1)) if free else None, "loaded": loaded}


def spend():
    rows = read_rows(OUT / "openrouter_spend.jsonl")
    return sum(r.get("cost") or 0 for r in rows), len(rows)


# ---------- page ----------
st.title("LLM baseline runs")
st.caption("P1/P3 of the NLU regex experiment. Read-only view over next_v2/experiment/outputs. All numbers measured locally; "
           "results are scored without bootstrap (the report uses 1,000-draw CIs).")


@st.fragment(run_every="10s")
def live():
    jobs = job_table()
    mac = machine()
    total_cost, n_calls = spend()
    running = [j for j in jobs if j["status"] == "running"]
    left = sum(j["remaining min"] for j in jobs)
    c = st.columns(5)
    c[0].metric("Queue", "running" if queue_running() else "stopped", running[0]["model"] + " · " + running[0]["role"] + " · " + running[0]["split"] if running else "")
    c[1].metric("Local work left", f"{left // 60} h {left % 60:02d} min" if left else "—",
                time.strftime("finish ≈ %H:%M", time.localtime(time.time() + left * 60)) if left else "")
    c[2].metric("Mac awake", "yes" if mac["awake_lock"] else "NO — may sleep", ("on AC" if mac["ac"] else "ON BATTERY") + f" · {mac['caffeinate']} wake locks")
    c[3].metric("Memory free", f"{mac['mem_free']}%" if mac["mem_free"] is not None else "?", "loaded: " + ", ".join(mac["loaded"]) if mac["loaded"] else "no model loaded")
    c[4].metric("OpenRouter spend", f"${total_cost:.2f}", f"{n_calls} calls · stop at ${SPEND_STOP:.0f}, cap ${SPEND_CAP:.0f}")
    st.progress(min(1.0, total_cost / SPEND_CAP), text=f"Spend vs ${SPEND_CAP:.0f} cap")

    if running:
        j = running[0]
        st.subheader(f"Now: {j['model']} · {j['role']} · {j['split']}  ({j['done']}/{j['expected']})")
        st.progress(j["progress"])
        df = pd.DataFrame({"call": range(1, len(j["_secs"]) + 1), "seconds": j["_secs"]})
        st.altair_chart(alt.Chart(df).mark_line(point=False).encode(x="call", y=alt.Y("seconds", title="seconds per call"))
                        .properties(height=180), width="stretch")

    st.subheader("Queue")
    view = pd.DataFrame([{k: v for k, v in j.items() if not k.startswith("_") and k != "file"} for j in jobs])
    st.dataframe(view, hide_index=True, width="stretch",
                 column_config={"progress": st.column_config.ProgressColumn("progress", min_value=0, max_value=1, format="percent")})

    st.subheader("Seconds per call (median), by model")
    lat = pd.DataFrame([{"model": j["model"], "job": f"{j['role']} · {j['split']}", "median s": j["p50 s"]} for j in jobs if j["p50 s"]])
    if not lat.empty:
        st.altair_chart(alt.Chart(lat).mark_bar().encode(x=alt.X("median s"), y=alt.Y("model", title=None), color="model",
                                                         row=alt.Row("job", title=None, header=alt.Header(labelAngle=0, labelAlign="left")))
                        .properties(height=60), width="content")

    with st.expander("Queue log (last 15 lines)"):
        log = OUT / "llm_local.log"
        st.code("\n".join(log.read_text().splitlines()[-15:]) if log.exists() else "no log", language="text")


live()


@st.fragment(run_every="20s")
def cand_length_panel():
    """Candidate-list length experiment (cand_length.py): progress and absent false matches by N."""
    files = sorted(OUT.glob("candlen_*.jsonl"))
    if not files:
        return
    import cand_length as CL
    st.header("Candidate-list length experiment")
    expected = 32 * (len(CL.NS) * len(CL.ARMS) - 1)
    prog, cells = [], []
    for model in CL.MODELS:
        p = CL.dest(model)
        raw = read_rows(p) if p.exists() else []
        secs = [r["seconds"] for r in raw if r.get("seconds")]
        prog.append({"model": model, "done": len(raw), "expected": expected, "progress": len(raw) / expected,
                     "median s": round(statistics.median(secs), 1) if secs else None})
        rows = CL.rows_of(model)
        for arm in CL.ARMS:
            for n in CL.NS:
                r = CL.rates([x for x in rows if x["arm"] == arm and x["n"] == n])
                if r["absent_fp"] is not None:
                    cells.append({"model": model, "arm": arm, "N": n, "absent FP": r["absent_fp"], "present acc": r["present_acc"]})
    st.dataframe(pd.DataFrame(prog), hide_index=True, width="stretch",
                 column_config={"progress": st.column_config.ProgressColumn("progress", min_value=0, max_value=1, format="percent")})
    if cells:
        df = pd.DataFrame(cells)
        for metric in ("absent FP", "present acc"):
            st.altair_chart(alt.Chart(df).mark_line(point=True).encode(
                x=alt.X("N:O"), y=alt.Y(f"{metric}:Q", scale=alt.Scale(domain=[0, 1])), color="model", strokeDash="arm")
                .properties(height=220, title=metric + " (partial while running)"), width="stretch")


cand_length_panel()


@st.fragment(run_every="20s")
def gen_panel():
    """Fine-tuned Qwen3-0.6B baseline (gen_baseline.py): training loss and prediction progress."""
    log = OUT / "gen_train_log.jsonl"
    if not log.exists():
        return
    rows = read_rows(log)
    if not rows:
        return
    st.header("Fine-tuned Qwen3-0.6B baseline")
    last = rows[-1]
    rate = last["elapsed"] / last["step"]
    left = (last["steps"] - last["step"]) * rate
    c = st.columns(3)
    c[0].metric("Training step", f"{last['step']}/{last['steps']}", f"loss {last['loss']:.3f}")
    c[1].metric("Training left", f"{int(left // 3600)} h {int(left % 3600 // 60):02d} min" if left else "done",
                time.strftime("finish ≈ %H:%M", time.localtime(last["ts"] + left)) if left else "")
    preds = {sp: len(read_rows(OUT / f"gen_qwen3-0.6b_{sp}.jsonl")) if (OUT / f"gen_qwen3-0.6b_{sp}.jsonl").exists() else 0
             for sp in ("calibration", "test", "dev")}
    c[2].metric("Predictions", " · ".join(f"{k} {v}" for k, v in preds.items()), "of 8736 · 8736 · 1170")
    df = pd.DataFrame(rows)
    st.altair_chart(alt.Chart(df).mark_line().encode(x="step", y=alt.Y("loss", scale=alt.Scale(type="log")))
                    .properties(height=200), width="stretch")


gen_panel()

st.header("Results so far")
st.caption("The fine-tuned 142M verifier rows are the reference. LLM outputs are used as returned (no threshold). "
           "Rows marked partial include only the documents finished so far.")
split_names = {"test": "Synthetic offer letters (test)", "cuad_test": "CUAD contracts (test, d1)",
               "fcc_test": "RealKIE FCC invoices (test, d1)", "dev": "Dev pilot, new writing style (d1)"}
jobs = job_table()
refs = verifier_refs()
for split, title in split_names.items():
    rows = [dict(r, kind="fine-tuned") for r in refs if r["split"] == split]
    for j in jobs:
        f = OUT / j["file"]
        if j["split"] != split or not j["done"]:
            continue
        s = score_file(str(f), f.stat().st_mtime)
        kind = "hosted reference" if j["_backend"] == "openrouter" else "local LLM ≤9B"
        rows.append(dict(split=split, system=f"{j['model']} · {j['role']}" + (" (partial)" if j["done"] < j["expected"] else ""), kind=kind, **s))
    if not rows:
        continue
    st.subheader(title)
    df = pd.DataFrame(rows)[["system", "kind", "recall", "worst", "absent_fp", "f1", "swap", "descriptions"]]
    st.dataframe(df.sort_values("f1", ascending=False), hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(c, format="%.3f") for c in ("recall", "worst", "absent_fp", "f1")})
    chart = alt.Chart(df).mark_circle(size=120).encode(
        x=alt.X("absent_fp", title="false matches on absent fields (lower is better)", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("recall", title="recall", scale=alt.Scale(domain=[0, 1])), color="kind", tooltip=["system", "recall", "absent_fp", "f1"])
    st.altair_chart(chart.properties(height=260), width="stretch")
