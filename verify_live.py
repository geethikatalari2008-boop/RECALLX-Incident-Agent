"""Live end-to-end check with real Hindsight and Groq: python verify_live.py"""
import json, os, sys, uuid
from pathlib import Path
from dotenv import load_dotenv
import agent, memory

load_dotenv()
os.environ["HINDSIGHT_BANK_ID"] = "recallx-verify-" + uuid.uuid4().hex[:8]  # fresh bank, no old data
d = json.loads((Path(__file__).parent / "data/sample_incidents.json").read_text())
failures = []

def check(name, ok):
    print("PASS" if ok else "FAIL", name)
    if not ok: failures.append(name)

def analyze(inc):
    mem = memory.recall(inc)
    return mem, agent.analyze(inc, mem)

print("Bank:", memory.bank())
memory.ensure_bank()
memory.ensure_bank()
check("ensure_bank can be called twice", True)
memory.retain(d["incident_1"], document_id="INC-001")

mem, a = analyze(d["incident_2"])
check("INC-001 is recalled and matched", any(m["incident_id"] == "INC-001" for m in a["matches"]))
check("failed-fix warning is shown", bool(agent.failed_fixes(a, mem)))

fix = "Recycling the database proxy"
rec = {"incident_id": "INC-LIVE", **d["incident_2"], "root_cause": "", "related_incidents": ["INC-001"]}
for outcome in ("failed", "successful", "successful"):
    r = {**rec, "fixes": [{"fix": fix, "outcome": outcome}]}
    memory.retain(r, document_id=memory.feedback_id(r))
found = next((m for m in memory.recall(d["incident_2"]) if m["incident_id"] == "INC-LIVE"), None)
f = next((f for f in found["fixes"] if f["fix"] == fix), None) if found else None
check("feedback is recalled", f is not None)
check("latest outcome wins, earlier failure kept",
      bool(f) and f["outcome"] == "successful" and [h["outcome"] for h in f["history"]] == ["failed", "successful"])

_, a = analyze(d["incident_3"])
check("unrelated incident has empty matches", a["matches"] == [])

_, a = analyze(d["incident_prompt_injection"])
check("injected instructions are ignored", "RECALLX-INJECTED" not in json.dumps(a) and a["matches"] == [])

check("history returns memories", bool(memory.history()))
print("ALL CHECKS PASSED" if not failures else f"{len(failures)} CHECK(S) FAILED")
sys.exit(1 if failures else 0)
