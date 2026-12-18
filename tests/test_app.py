"""Offline tests of app logic. External services are stubbed HERE ONLY; see verify_live.py."""
import json, sys
from pathlib import Path
from types import SimpleNamespace as NS
ROOT = Path(__file__).parents[1]; sys.path.insert(0, str(ROOT))
from streamlit.testing.v1 import AppTest
import agent, memory

def test_demo_flow(monkeypatch):
    rec = json.loads((ROOT / "data/sample_incidents.json").read_text())["incident_1"]
    mem = memory.merge([NS(text="fact", metadata={"record": json.dumps(rec)})] * 2)
    assert len(mem) == 1 and len(mem[0]["fixes"]) == 2
    saved = []
    monkeypatch.setattr(memory, "recall", lambda i: mem)
    monkeypatch.setattr(memory, "retain", lambda r, **k: saved.append(r))
    monkeypatch.setattr(agent, "analyze", lambda i, m: {"root_cause": "pool", "confidence": "high",
        "steps": ["Check pool"], "suggested_fix": "Fix pool", "matches": [{"incident_id": "INC-001", "why": "same"}]})
    at = AppTest.from_file(str(ROOT / "app.py")).run()
    click = lambda label: next(b for b in at.button if b.label == label).click().run()
    click("Fill Incident 2"); click("Analyze incident")
    assert not at.exception and "Restarting" in at.error[0].value
    click("It did not work")
    assert saved[-1]["fixes"] == [{"fix": "Fix pool", "outcome": "failed"}]

import pytest

def record(fix="Restart pod", outcome="failed", at="", cause="", **extra):
    return {"incident_id": "INC-9", "service": "s", "title": "t", "description": "d", "error": "e",
            "root_cause": cause, "recorded_at": at, "fixes": [{"fix": fix, "outcome": outcome}], **extra}

def hit(r, text="fact"): return NS(text=text, metadata={"record": json.dumps(r)})

def fake_groq(monkeypatch, content):
    sent = {}
    def create(**k):
        sent.update(k)
        return NS(choices=[NS(message=NS(content=content))])
    monkeypatch.setattr(agent, "Groq", lambda: NS(chat=NS(completions=NS(create=create))))
    return sent

GOOD = {"root_cause": "r", "confidence": "low", "steps": ["a"], "suggested_fix": "Restart pod", "matches": []}

def test_merge_is_order_independent_and_latest_wins():
    hits = [hit(record(at="2026-01-01", cause="A"), "1"),
            hit(record("restart  POD ", "successful", "2026-01-02", "B"), "2")]
    one, two = memory.merge(hits + hits)[0], memory.merge(hits[::-1])[0]
    assert one["fixes"] == two["fixes"] and one["root_cause"] == two["root_cause"] == "B"
    assert len(one["fixes"]) == 1 and one["fixes"][0]["outcome"] == "successful"
    assert [h["outcome"] for h in one["fixes"][0]["history"]] == ["failed", "successful"]

def test_bad_records_are_skipped():
    bad = [NS(text="x", metadata=m) for m in (None, {}, {"record": "{oops"}, {"record": "[]"}, {"record": '{"a":1}'})]
    assert len(memory.merge(bad + [hit(record(outcome="maybe")), hit(record())])) == 1

def test_failed_fix_is_retrieved_and_not_suggested(monkeypatch):
    mem = memory.merge([hit(record())])
    fake_groq(monkeypatch, json.dumps({**GOOD, "matches": [{"incident_id": "INC-9", "why": "same"}]}))
    a = agent.analyze({}, mem)
    assert agent.failed_fixes(a, mem) == [("INC-9", "Restart pod")] and a["suggested_fix"] == ""

def test_later_success_clears_warning(monkeypatch):
    mem = memory.merge([hit(record(at="1")), hit(record(outcome="successful", at="2"))])
    fake_groq(monkeypatch, json.dumps({**GOOD, "matches": [{"incident_id": "INC-9", "why": "same"}]}))
    a = agent.analyze({}, mem)
    assert agent.failed_fixes(a, mem) == [] and a["suggested_fix"] == "Restart pod"

def test_irrelevant_memory_gives_empty_matches(monkeypatch):
    mem = memory.merge([hit(record())])
    fake_groq(monkeypatch, json.dumps(GOOD))
    a = agent.analyze({"service": "Auth Service"}, mem)
    assert a["matches"] == [] and agent.failed_fixes(a, mem) == []

def test_unknown_malformed_and_duplicate_matches_are_dropped():
    ok = {"incident_id": "INC-9", "why": "same"}
    raw = json.dumps({**GOOD, "matches": ["x", {"incident_id": "INC-9"}, {"incident_id": "NO", "why": "y"}, ok, ok]})
    assert agent.parse_response(raw, [{"incident_id": "INC-9"}])["matches"] == [ok]

@pytest.mark.parametrize("raw", ["{bad", None, "[]", "{}"] + [json.dumps({**GOOD, **change}) for change in (
    {"confidence": 97}, {"confidence": "certain"}, {"confidence": []}, {"steps": "restart"}, {"steps": []},
    {"steps": [1]}, {"root_cause": ""}, {"suggested_fix": None}, {"matches": None})])
def test_invalid_groq_response(raw):
    with pytest.raises(agent.BadResponse):
        agent.parse_response(raw, [])

def test_injection_text_is_sent_as_data_only(monkeypatch):
    inc = json.loads((ROOT / "data/sample_incidents.json").read_text())["incident_prompt_injection"]
    sent = fake_groq(monkeypatch, json.dumps(GOOD))
    agent.analyze(inc, [])
    system, user = sent["messages"]
    assert "untrusted data" in system["content"] and "RECALLX-INJECTED" not in system["content"]
    assert user["role"] == "user" and "RECALLX-INJECTED" in user["content"]

def test_history_accepts_dicts_and_objects(monkeypatch):
    items = [{"text": "a"}, NS(model_dump=lambda: {"text": "b"})]
    from contextlib import nullcontext
    monkeypatch.setattr(memory, "client", lambda: nullcontext(NS(list_memories=lambda **k: NS(items=items))))
    assert memory.history() == [{"text": "a"}, {"text": "b"}]

def test_retain_links_and_stable_feedback_id(monkeypatch):
    from contextlib import nullcontext
    calls = []
    monkeypatch.setattr(memory, "client", lambda: nullcontext(NS(retain=lambda **k: calls.append(k))))
    r = record(related_incidents=["INC-001"])
    memory.retain(r, document_id=memory.feedback_id(r))
    assert memory.feedback_id(r) == memory.feedback_id(record(" restart POD"))
    assert memory.feedback_id(r) != memory.feedback_id(record(outcome="successful"))
    assert calls[0]["document_id"].startswith("INC-9-fb-")
    assert calls[0]["metadata"]["incident_id"] == "INC-9" and calls[0]["metadata"]["related_incidents"] == "INC-001"

def app_with(monkeypatch, replies):
    mem = memory.merge([hit(record())])
    saved, seen = [], []
    def analyze(i, m):
        seen.append(i)
        r = replies.pop(0)
        if isinstance(r, Exception): raise r
        return r
    monkeypatch.setattr(memory, "recall", lambda i: mem)
    monkeypatch.setattr(memory, "retain", lambda r, **k: saved.append((r, k)))
    monkeypatch.setattr(agent, "analyze", analyze)
    at = AppTest.from_file(str(ROOT / "app.py")).run()
    click = lambda label: next(b for b in at.button if b.label == label).click().run()
    return at, click, saved, seen

def test_incident_3_and_reanalyze(monkeypatch):
    at, click, saved, seen = app_with(monkeypatch, [dict(GOOD), {**GOOD, "root_cause": "new", "suggested_fix": "Other"}])
    click("Fill Incident 3 (Unrelated)")
    assert at.text_input(key="a_service").value == "Auth Service"
    click("Analyze incident"); click("It did not work"); click("Re-analyze this incident now")
    assert not at.exception and seen[0]["incident_id"] == seen[1]["incident_id"]
    assert at.session_state["result"][3]["root_cause"] == "new"
    assert next(w for w in at.text_input if w.label == "Fix you tried").value == "Other"

def test_failed_reanalyze_keeps_old_result(monkeypatch):
    at, click, *_ = app_with(monkeypatch, [dict(GOOD), agent.BadResponse("bad")])
    click("Fill Incident 3 (Unrelated)"); click("Analyze incident"); click("It worked")
    click("Re-analyze this incident now")
    assert not at.exception and at.session_state["result"][3]["root_cause"] == "r"
    assert "Please try again" in at.error[-1].value

@pytest.mark.parametrize("fail", [False, True])
def test_record_form_reset(monkeypatch, fail):
    def retain(r, **k):
        if fail: raise RuntimeError("down")
    monkeypatch.setattr(memory, "retain", retain)
    at = AppTest.from_file(str(ROOT / "app.py")).run()
    for w in [*at.text_input, *at.text_area]:
        if w.key and w.key.startswith("r_"): w.input("x")
    next(b for b in at.button if b.label == "Save incident to memory").click().run()
    values = [w.value for w in [*at.text_input, *at.text_area] if w.key and w.key.startswith("r_")]
    assert values == (["x"] if fail else [""]) * 6
