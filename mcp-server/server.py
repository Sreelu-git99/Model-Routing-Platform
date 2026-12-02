"""
MCP server for the support-triage platform.

AI agents (Claude, IDE assistants, LangGraph agents) connect here over MCP and get
tools for triaging support tickets. Every tool call goes through the triage router,
so routing, the LiteLLM gateway and fallbacks still apply.
"""
import os
import httpx
from starlette.requests import Request
from starlette.responses import JSONResponse
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings

ROUTER_URL = os.environ.get("ROUTER_URL", "http://triage-router:8000")

mcp = MCPServer(
    name="support-triage",
    instructions="Tools for classifying customer support tickets and drafting replies. "
                 "Use triage_ticket for any customer message.",
)


@mcp.tool()
def triage_ticket(text: str, router: str = "hybrid") -> dict:
    """Classify a customer support ticket and draft a reply.

    Returns the category (billing, account, technical, other), priority (low, medium, high),
    a short reply draft, and which model tier handled it.

    Args:
        text: the customer's message
        router: how to pick the model: "keyword", "llm" or "hybrid" (default)
    """
    r = httpx.post(f"{ROUTER_URL}/triage", json={"text": text, "router": router}, timeout=240)
    r.raise_for_status()
    data = r.json()
    return {
        "category": data["result"].get("category") if isinstance(data["result"], dict) else None,
        "priority": data["result"].get("priority") if isinstance(data["result"], dict) else None,
        "reply": data["result"].get("reply") if isinstance(data["result"], dict) else data["result"],
        "model_tier": data["tier_requested"],
        "router_used": data["router_used"],
        "latency_ms": data["latency_ms"],
    }


@mcp.tool()
def routing_stats() -> dict:
    """How many tickets the fast and smart models have handled, and the median latency."""
    r = httpx.get(f"{ROUTER_URL}/stats", timeout=10)
    r.raise_for_status()
    return r.json()


@mcp.custom_route("/healthz", methods=["GET"])
async def health(request: Request) -> JSONResponse:
    # Used by the Kubernetes readiness/liveness probes
    return JSONResponse({"ok": True})


if __name__ == "__main__":
    mcp.run(
        transport="streamable-http",
        host="0.0.0.0",
        port=8001,
        stateless_http=True,       # no per-client session state, so it can run as several replicas
        # Only accept requests addressed to these hosts (protects against DNS-rebinding attacks)
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=["localhost:*", "127.0.0.1:*", "mcp-server:*",
                           "mcp-server.llm-router.svc.cluster.local:*"],
            allowed_origins=["http://localhost:*", "http://127.0.0.1:*"],
        ),
    )