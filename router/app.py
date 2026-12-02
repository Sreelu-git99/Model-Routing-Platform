import os, time, json
from fastapi import FastAPI
from pydantic import BaseModel
from openai import OpenAI

from dotenv import load_dotenv
load_dotenv()

client = OpenAI(base_url=os.environ["GATEWAY_URL"] + "/v1",
                api_key=os.environ["LITELLM_MASTER_KEY"])
app = FastAPI()

# Which router to use when a request doesn't say: "keyword" or "llm"
DEFAULT_ROUTER = os.environ.get("ROUTER_MODE", "keyword")
STATS = {"fast": 0, "smart": 0, "latency_ms": []}


# ---------- Router 1: keyword rules ----------
COMPLEX_HINTS = ["refund", "charged twice", "dispute", "cancel", "legal",
                 "not working since", "escalate", "fraud"]

def keyword_router(ticket: str) -> str:
    t = ticket.lower()
    if len(t.split()) > 60 or any(k in t for k in COMPLEX_HINTS):
        return "smart"
    return "fast"


# ---------- Router 2: the fast model decides ----------
CLASSIFY_PROMPT = """Classify this customer support ticket as SIMPLE or COMPLEX.

SIMPLE = a generic how-to or information question with one clear answer, that does not customer's worry or anger. Understand the context clearly.
COMPLEX = money problems (refunds, wrong or extra charges), security or account takeover,
legal requests, outages blocking people's work, angry or repeated complaints,
or problems the customer already tried to fix without success.

Examples:
"How do I change my profile picture?" -> SIMPLE
"What time does support open?" -> SIMPLE
"You billed my card three times and support ignored my last two emails." -> COMPLEX
"I got a login alert from a device I don't own and my password no longer works." -> COMPLEX

Reply with exactly one word: SIMPLE or COMPLEX.

Ticket: {ticket}"""

def llm_router(ticket: str) -> str:
    try:
        resp = client.chat.completions.create(
            model="fast",
            messages=[{"role": "user", "content": CLASSIFY_PROMPT.format(ticket=ticket)}],
            temperature=0,
            max_tokens=5,
        )
        answer = resp.choices[0].message.content.strip().upper()
        return "smart" if "COMPLEX" in answer else "fast"
    except Exception:
        return keyword_router(ticket)      # if the classifier fails, fall back to keywords

def hybrid_router(ticket: str) -> str:
    if keyword_router(ticket) == "smart":
        return "smart"              # obvious case: decided for free
    return llm_router(ticket)       # no keyword matched: let the small model double-check


# ---------- The triage endpoint ----------
PROMPT = """You are a support triage assistant. Return JSON with keys:
category (billing|account|technical|other), priority (low|medium|high), reply (2-3 sentences).
For security related problems (account takeovers, unknown logins, changed email or password) ensure the reply tells the customer to secure their account
and that our team will help.
Ticket: {ticket}"""

class Ticket(BaseModel):
    text: str
    force_tier: str | None = None    # "fast" or "smart": skip routing (used by the eval)
    router: str | None = None        # "keyword" or "llm": override DEFAULT_ROUTER

ROUTERS = {"keyword": keyword_router, "llm": llm_router, "hybrid": hybrid_router}

@app.post("/triage")
def triage(t: Ticket):
    start = time.time()

    # 1. Decide which model to use
    if t.force_tier:
        tier, router_used = t.force_tier, "forced"
    else:
        router_used = t.router or DEFAULT_ROUTER
        tier = ROUTERS.get(router_used, keyword_router)(t.text)
    
    route_ms = int((time.time() - start) * 1000)

    # 2. Ask the chosen model to triage the ticket
    resp = client.chat.completions.create(
        model=tier,
        messages=[{"role": "user", "content": PROMPT.format(ticket=t.text)}],
        response_format={"type": "json_object"},
    )
    content = resp.choices[0].message.content
    try:
        result = json.loads(content)
    except json.JSONDecodeError:
        result = content                   # small models sometimes break the JSON

    ms = int((time.time() - start) * 1000)  # total time, including routing
    STATS[tier] += 1
    STATS["latency_ms"].append(ms)
    return {"router_used": router_used,
            "tier_requested": tier,
            "model_served": resp.model,
            "route_ms": route_ms,
            "latency_ms": ms,
            "result": result}

@app.get("/stats")
def stats():
    lat = sorted(STATS["latency_ms"]) or [0]
    return {"fast": STATS["fast"], "smart": STATS["smart"], "p50_ms": lat[len(lat) // 2]}

@app.get("/healthz")
def health():
    return {"ok": True}