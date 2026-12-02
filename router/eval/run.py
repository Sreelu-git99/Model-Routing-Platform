"""
Compare four setups on the same tickets:
  keyword = keyword rules pick the model
  llm     = the fast model reads the ticket and picks the model
  smart   = always use the big model
  fast    = always use the small model

Run:  python eval/run.py
"""
import json
import time
import requests

URL = "http://localhost:8000/triage"
MODES = ["keyword", "llm", "hybrid", "smart", "fast"]

# Load the labeled tickets
with open("eval/tickets.jsonl") as f:
    tickets = [json.loads(line) for line in f if line.strip()]


def ask(text, mode):
    body = {"text": text}
    if mode in ("keyword", "llm", "hybrid"):
        body["router"] = mode              # let this router decide
    else:
        body["force_tier"] = mode          # force a model for the baselines
    start = time.time()
    try:
        data = requests.post(URL, json=body, timeout=240).json()
    except Exception as e:
        print("   error:", e)
        data = {}
    seconds = time.time() - start
    return data, seconds


# Warm up both models so the first slow load isn't counted
print("Warming up...")
ask("How do I reset my password?", "fast")
ask("How do I reset my password?", "smart")

results = []
for mode in MODES:
    print(f"\n--- {mode} ---")
    for t in tickets:
        data, seconds = ask(t["text"], mode)
        result = data.get("result", {})
        category = result.get("category", "") if isinstance(result, dict) else ""
        row = {
            "mode": mode,
            "id": t["id"],
            "tier": data.get("tier_requested", ""),
            "expected_tier": t["expected_tier"],
            "correct": category.lower() == t["category"],
            "seconds": seconds,
        }
        results.append(row)
        print(f"#{t['id']:>2}  {row['tier']:5}  {seconds:5.1f}s  correct={row['correct']}")

# Save every result
with open("eval/results.json", "w") as f:
    json.dump(results, f, indent=2)

# Summary table
print("\nMode     Accuracy   Avg time   Sent to fast")
summary = {}
for mode in MODES:
    rows = [r for r in results if r["mode"] == mode]
    accuracy = 100 * sum(r["correct"] for r in rows) / len(rows)
    avg_time = sum(r["seconds"] for r in rows) / len(rows)
    to_fast = 100 * sum(r["tier"] == "fast" for r in rows) / len(rows)
    summary[mode] = (accuracy, avg_time)
    print(f"{mode:8} {accuracy:6.0f}%   {avg_time:6.1f}s    {to_fast:5.0f}%")

# Did each router pick the tier we expected? And how does it compare with always-smart?
acc_s, time_s = summary["smart"]
for router in ("keyword", "llm", "hybrid"):
    rows = [r for r in results if r["mode"] == router]
    routing_acc = 100 * sum(r["tier"] == r["expected_tier"] for r in rows) / len(rows)
    acc_r, time_r = summary[router]
    print(f"\n{router} router: picked the expected tier {routing_acc:.0f}% of the time")
    change = 100 * (time_s - time_r) / time_s
    speed = f"{change:.0f}% faster" if change >= 0 else f"{-change:.0f}% slower"
    print(f"  vs always-smart: {speed}, accuracy {acc_r - acc_s:+.0f} points")