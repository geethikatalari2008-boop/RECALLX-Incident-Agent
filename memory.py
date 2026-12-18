"""Hindsight is the only memory store. Each record is one document; its JSON travels in metadata."""
import hashlib, json, os, uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from hindsight_client import Hindsight

@contextmanager
def client():
    # One client per operation: Streamlit reruns on different threads.
    c = Hindsight(base_url=os.getenv("HINDSIGHT_BASE_URL", "https://api.hindsight.vectorize.io"),
                  api_key=os.getenv("HINDSIGHT_API_KEY") or None, timeout=120)
    try: yield c
    finally: c.close()

def bank(): return os.getenv("HINDSIGHT_BANK_ID", "recallx-demo")

def ensure_bank():
    with client() as c:
        c.create_bank(bank_id=bank(), name="RECALLX incidents")

def as_text(r):
    fixes = " ".join(f"Fix '{f['fix']}' was {f['outcome'].upper()}." for f in r["fixes"])
    return (f"Incident {r['incident_id']} on service {r['service']}: {r['title']}. {r['description']} "
            f"Error: {r['error']}. Root cause: {r['root_cause'] or 'unknown'}. {fixes}")

def norm(text): return " ".join(text.split()).casefold()

def feedback_id(r):
    """Same feedback twice -> same document. A different outcome or cause -> a new one, so history is kept."""
    key = "|".join([norm(r["root_cause"])] + [f"{norm(f['fix'])}|{f['outcome']}" for f in r["fixes"]])
    return f"{r['incident_id']}-fb-{hashlib.sha256(key.encode()).hexdigest()[:12]}"

def retain(r, document_id=None):
    r = {**r, "recorded_at": datetime.now(timezone.utc).isoformat()}
    links = {"incident_id": r["incident_id"], "related_incidents": ",".join(r.get("related_incidents", []))}
    with client() as c:
        c.retain(bank_id=bank(), content=as_text(r), context="software incident report",
                 document_id=document_id or f"{r['incident_id']}-{uuid.uuid4().hex[:6]}",
                 timestamp=datetime.now(timezone.utc), metadata={"record": json.dumps(r), **links})

def parse(raw):
    """Return a stored record, or None if it is unusable."""
    try:
        r = json.loads(raw)
        texts = [r[k] for k in ("incident_id", "service", "title", "description", "error")]
        texts += [r.get("root_cause") or "", r.get("recorded_at") or ""] + [f["fix"] for f in r["fixes"]]
        related = r.get("related_incidents", [])
        ok = (all(isinstance(t, str) for t in texts + related) and isinstance(related, list)
              and all(f["outcome"] in ("successful", "failed") for f in r["fixes"]))
    except (ValueError, TypeError, KeyError, AttributeError):
        return None
    return {**r, "root_cause": r.get("root_cause") or ""} if ok else None

def merge(results):
    """One entry per incident, in recall rank order. Latest outcome wins; older outcomes stay in 'history'."""
    records, facts = {}, {}
    for x in results:
        r = parse((x.metadata or {}).get("record"))
        if not r: continue
        iid = r["incident_id"]
        records.setdefault(iid, {})[json.dumps(r, sort_keys=True)] = r
        facts.setdefault(iid, {})[x.text] = None
    merged = []
    for iid, group in records.items():
        ordered = [group[k] for k in sorted(group, key=lambda k: (group[k].get("recorded_at") or "", k))]
        fixes = {}
        for r in ordered:
            at = r.get("recorded_at") or ""
            for n, f in enumerate(r["fixes"]):
                e = fixes.setdefault(norm(f["fix"]), {"order": (at, n, norm(f["fix"])), "seen": {}})
                # Equal times (old records): 'failed' sorts last, so the warning is kept.
                e["seen"][(at, f["outcome"] == "failed", f["outcome"])] = f["fix"]
        out = []
        for e in sorted(fixes.values(), key=lambda e: e["order"]):
            seen = sorted(e["seen"])
            out.append({"fix": e["seen"][seen[-1]], "outcome": seen[-1][2],
                        "history": [{"outcome": o, "at": at} for at, _, o in seen]})
        causes = [r["root_cause"] for r in ordered if r["root_cause"]]
        merged.append({**ordered[-1], "root_cause": causes[-1] if causes else "", "fixes": out,
                       "related_incidents": sorted({i for r in ordered for i in r.get("related_incidents", [])}),
                       "facts": list(facts[iid])})
    return merged

def recall(inc):
    q = f"Service {inc['service']}: {inc['title']}. {inc['description']} Error: {inc['error']}"
    with client() as c:
        return merge(c.recall(bank_id=bank(), query=q[:1500], budget="mid", max_tokens=4096).results)

def history():
    with client() as c:
        items = c.list_memories(bank_id=bank(), limit=200).items
    return [i if isinstance(i, dict) else i.model_dump() for i in items]
