import json, uuid
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
import agent, memory

load_dotenv()
st.set_page_config(page_title="RECALLX", page_icon="🧠", layout="wide")
st.title("RECALLX")
st.caption("AI Incident Response Agent. Every incident teaches. Every solution makes us smarter.")

def run(label, fn, *args):
    try:
        with st.spinner(label): return True, fn(*args)
    except Exception as e:
        hint = "Please try again" if isinstance(e, agent.BadResponse) else "Check your .env keys and connection"
        st.error(f"{label} failed: {e}. {hint}.")
        return False, None

def new_id(): return "INC-" + uuid.uuid4().hex[:6].upper()

def fields(prefix):
    d = {k: st.text_input(label, key=prefix + k) for k, label in
         [("title", "Incident title"), ("service", "Service")]}
    d["description"] = st.text_area("Description", key=prefix + "description")
    d["error"] = st.text_area("Error details", key=prefix + "error")
    return d

def analyze_incident(iid, inc):
    ok, mem = run("Recalling from Hindsight", memory.recall, inc)
    if not ok: return False
    ok, a = run("Analyzing with Groq", agent.analyze, {**inc, "incident_id": iid}, mem)
    if ok:
        st.session_state.result = (iid, inc, mem, a)
        st.session_state.round = st.session_state.get("round", 0) + 1  # fresh feedback boxes
    return ok

def fill(name):
    r = json.loads((Path(__file__).parent / "data/sample_incidents.json").read_text())[name]
    for k, v in r.items(): st.session_state["a_" + k] = v

with st.sidebar:
    st.subheader("Demo setup")
    st.write(f"Memory bank: `{memory.bank()}`")
    if st.button("Create bank and load Incident 1", type="primary"):
        r = json.loads((Path(__file__).parent / "data/sample_incidents.json").read_text())["incident_1"]
        def seed():
            memory.ensure_bank()
            memory.retain(r, document_id=r["incident_id"])
        if run("Saving to Hindsight", seed)[0]: st.success("INC-001 saved to Hindsight.")
    if st.button("Fill Incident 2"): fill("incident_2")
    if st.button("Fill Incident 3 (Unrelated)"): fill("incident_3")

t1, t2, t3 = st.tabs(["Analyze incident", "Record past incident", "Memory history"])

with t1:
    left, right = st.columns([2, 3], gap="large")
    with left:
        inc = fields("a_")
        if st.button("Analyze incident", type="primary"):
            st.session_state.pop("result", None)
            if not all(inc.values()): st.warning("Fill in all four fields.")
            else: analyze_incident(new_id(), inc)
    with right:
        if "result" not in st.session_state:
            st.info("Submit an incident to see the analysis and the memories behind it.")
        else:
            iid, cur, mem, a = st.session_state.result
            for past, fix in agent.failed_fixes(a, mem):
                st.error(f"Failed before ({past}): {fix}")
            st.subheader("Possible root cause")
            st.write(f"{a['root_cause']} (confidence: {a['confidence']})")
            st.subheader("Recommended resolution")
            for n, s in enumerate(a["steps"], 1): st.write(f"{n}. {s}")
            st.subheader("Memory evidence")
            if not a["matches"]: st.write("No relevant past incident was recalled.")
            by_id = {m["incident_id"]: m for m in mem}
            for match in a["matches"]:
                m = by_id[match["incident_id"]]
                with st.container(border=True):
                    st.markdown(f"**{m['incident_id']}: {m['title']}** ({m['service']})")
                    st.write(f"Why relevant: {match['why']}")
                    st.write(f"Past root cause: {m['root_cause'] or 'unknown'}")
                    for f in m["fixes"]:
                        earlier = f["outcome"] == "successful" and any(h["outcome"] == "failed" for h in f.get("history", []))
                        st.write(("✅ " if f["outcome"] == "successful" else "❌ ") + f["fix"]
                                 + (" (failed earlier)" if earlier else ""))
                    with st.expander("Facts returned by Hindsight"):
                        for t in m["facts"]: st.write(f"- {t}")
            st.subheader("Feedback")
            fix = st.text_input("Fix you tried", a["suggested_fix"], key=f"fix{iid}-{st.session_state.get('round', 0)}")
            cause = st.text_input("Confirmed root cause (optional)", key=f"cause{iid}-{st.session_state.get('round', 0)}")
            good, bad = st.columns(2)
            outcome = ("successful" if good.button("It worked") else
                       "failed" if bad.button("It did not work") else None)
            if outcome and fix:
                rec = {"incident_id": iid, **cur, "root_cause": cause,
                       "fixes": [{"fix": fix, "outcome": outcome}],
                       "related_incidents": [x["incident_id"] for x in a["matches"] if x["incident_id"] != iid]}
                if run("Saving outcome", lambda: memory.retain(rec, document_id=memory.feedback_id(rec)))[0]:
                    st.session_state.saved_feedback = (iid, outcome)
            saved = st.session_state.get("saved_feedback")
            if saved and saved[0] == iid:
                st.success(f"Saved as {saved[1]}.")
                if st.button("Re-analyze this incident now") and analyze_incident(iid, cur):
                    del st.session_state["saved_feedback"]
                    st.rerun()

with t2:
    if st.session_state.pop("reset_record_form", False):
        st.session_state.update({"r_title": "", "r_service": "", "r_description": "", "r_error": "",
                                 "r_cause": "", "r_fix": "", "r_outcome": "successful"})
    d = fields("r_")
    cause = st.text_input("Root cause", key="r_cause")
    fix = st.text_input("Attempted fix", key="r_fix")
    outcome = st.radio("Verified outcome", ["successful", "failed"], horizontal=True, key="r_outcome")
    if st.button("Save incident to memory"):
        if not (all(d.values()) and fix): st.warning("Fill in the incident fields and the attempted fix.")
        else:
            rec = {"incident_id": new_id(), **d, "root_cause": cause, "fixes": [{"fix": fix, "outcome": outcome}]}
            if run("Saving to Hindsight", memory.retain, rec)[0]:
                st.session_state.reset_record_form = True
                st.session_state.saved_id = rec["incident_id"]
                st.rerun()
    if "saved_id" in st.session_state: st.success(f"Saved {st.session_state.pop('saved_id')}.")

with t3:
    if st.button("Load memory history"):
        ok, items = run("Reading Hindsight", memory.history)
        if ok:
            if not items: st.info("The bank is empty. Load Incident 1 from the sidebar.")
            for i in items: st.write(f"- {i.get('text', '')}")
