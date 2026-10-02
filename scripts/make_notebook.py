"""Generate demos.ipynb — demo 1 (vLLM inference) and demo 2 (LangGraph).

Written as a generator so the cell split is deliberate: code cells hold code
that runs, markdown holds everything that is only read.
"""

import json
from pathlib import Path

cells: list[dict] = []


def md(text: str) -> None:
    cells.append({"cell_type": "markdown", "metadata": {},
                  "source": text.strip("\n").splitlines(keepends=True)})


def code(text: str) -> None:
    cells.append({"cell_type": "code", "metadata": {}, "outputs": [],
                  "execution_count": None,
                  "source": text.strip("\n").splitlines(keepends=True)})


# ---------------------------------------------------------------- demo 1 ----

md("""
# Deploying LLMs and Agents On-Prem

**Demo 1** — serving a model with vLLM, and what it costs.
**Demo 2** — a LangGraph agent on that model: state, nodes, edges, and the loop.

Everything here talks to a real Qwen3.5-27B-FP8 on one H100. Nothing is mocked.
""")

md("""
## 1 · The model is already serving

vLLM is running in a container. Starting it from inside this notebook would not
work: `from vllm import LLM` loads the weights into *this* process and takes the
whole card, and then nothing else could use it — including this notebook's own
HTTP calls. A server is a server.

This is the command behind it:

```bash
docker run -d --name vllm --gpus all --shm-size 16g -p 8000:8000 \\
  -v /home/ubuntu/hf-cache:/root/.cache/huggingface \\
  vllm/vllm-openai:latest \\
  --model Qwen/Qwen3.5-27B-FP8 \\
  --served-model-name qwen3 \\
  --max-model-len 32768 \\
  --gpu-memory-utilization 0.90 \\
  --max-num-seqs 32 \\
  --tool-call-parser qwen3_coder \\
  --reasoning-parser qwen3 \\
  --enable-auto-tool-choice
```
""")

code("""
BASE = "http://127.0.0.1:8000/v1"
MODEL = "qwen3"
INR_PER_HOUR = 229.64        # H100 80GB, JarvisLabs IN2, on-demand
INR_PER_USD = 88.0

import json, time, urllib.request

def post(path, body, timeout=180):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)

def get(path, timeout=30):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.load(r)

served = get("/models")["data"][0]
print("served as :", served["id"])
print("real model:", served["root"])
print("max length:", served["max_model_len"])
""")

md("""
Note `served_model_name`. The application asks for `qwen3`; which checkpoint
that is, is a deployment decision. Swapping the model is a restart, not a code
change.
""")

md("""
## 2 · It speaks OpenAI

This is the whole reason a serving engine is worth running. Change the base URL
and your existing code works — no new SDK, no new request format.
""")

code("""
reply = post("/chat/completions", {
    "model": MODEL,
    "messages": [{"role": "user", "content": "Explain KV cache in one sentence."}],
    "temperature": 0.2,
    "max_tokens": 120,
})
print("content:", reply["choices"][0]["message"]["content"])
print("usage  :", reply["usage"])
""")

md("""
### Read that output before moving on

`content` is **None**. The request succeeded — HTTP 200, no error, no warning.

Look at `usage`: `completion_tokens: 120`, of which `reasoning_tokens: 120`.
Every token of the budget went into thinking and the model never reached the
answer. We asked for 120 tokens and it spent all of them deliberating.

This is what a silent failure looks like. Nothing crashed, `try/except` catches
nothing. Code that does `...["content"].strip()` raises `AttributeError` three
layers from the cause; code that logs an empty string tells nobody for a week.

How much room does one sentence actually need? Measure it.
""")

code("""
def budget(max_tokens):
    r = post("/chat/completions", {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Explain KV cache in one sentence."}],
        "temperature": 0.2, "max_tokens": max_tokens,
    })
    msg, usage = r["choices"][0]["message"], r["usage"]
    print(f"max_tokens={max_tokens:5}  finish={r['choices'][0]['finish_reason']:6}  "
          f"reasoning={usage['completion_tokens_details']['reasoning_tokens']:5}  "
          f"answer={len(msg.get('content') or ''):4} chars")

for n in (120, 600, 1200):
    budget(n)
""")

md("""
It spends roughly **1,130 tokens thinking** before it writes a one-sentence
answer. Under about 1,200 you get nothing at all.

**`finish_reason` is the signal.** `"length"` means it ran out of room mid-
thought; `"stop"` means it actually finished. That one field is the difference
between a silent empty answer and a detectable fault — check it in production
code, because the HTTP status will not tell you.

One more thing worth knowing: `reasoning_content` comes back **empty** here
even though 1,130 tokens went into reasoning. You pay for those tokens and you
cannot read them. The only evidence they existed is the usage count.
""")

md("""
Two ways out. Give it room to think *and* answer, or tell it not to think.
""")

code("""
# The same thing with the official OpenAI client. Two arguments differ.
from openai import OpenAI

client = OpenAI(base_url=BASE, api_key="EMPTY")

out = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "Name three 90s rock bands. Just the names."}],
    max_tokens=60,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},   # no deliberation
)
print(out.choices[0].message.content)
""")

md("""
## 3 · Thinking is on by default, and it is not free

Qwen3.5 reasons before it answers. For a hard question that is what you want.
For *"which of these four workers runs next"* it is pure cost — you pay for
tokens the user never sees, and as we just saw, it can eat the whole budget.

Measure it rather than assume it.
""")

code("""
def timed(label, extra=None, prompt="Reply with exactly: ready"):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0, "max_tokens": 300}
    if extra:
        body.update(extra)
    t0 = time.time()
    r = post("/chat/completions", body)
    dt = time.time() - t0
    print(f"{label:24} {dt:5.2f}s   completion_tokens={r['usage']['completion_tokens']:4}")
    return dt

NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}
timed("thinking on (default)")
timed("thinking off", NO_THINKING)
""")

md("""
Same answer, a fraction of the tokens. The DJ in demo 3 turns thinking off for
every routing decision — measured at **2.44s → 0.90s** and **189 → 66** tokens
for one supervisor hop, four hops per request.
""")

md("""
## 4 · Tool calling

Everything agentic rests on this. The model does not call anything itself: it
emits a structured request, your code decides whether to honour it.

The flag that makes it work is `--tool-call-parser qwen3_coder`. Get it wrong
and tool calls come back as prose in `content`, the API still returns 200, and
your agent silently never acts.
""")

code("""
TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}]

r = post("/chat/completions", {
    "model": MODEL,
    "messages": [{"role": "user", "content": "Do I need an umbrella in Chennai today?"}],
    "tools": TOOLS,
    "tool_choice": "auto",
    "temperature": 0.0,
    "max_tokens": 300,
    **NO_THINKING,
})
msg = r["choices"][0]["message"]
print("content   :", msg.get("content"))
print("tool_calls:", json.dumps(msg.get("tool_calls"), indent=2))
""")

md("""
`content` is empty and `tool_calls` is populated. That is the parser working.
If you ever see the function call sitting in `content` as text, the parser is
wrong for your model.
""")

md("""
## 5 · What it costs

One GPU costs the same per hour whether one person is asking or thirty. So the
price per token is decided by **utilisation**, not by the hourly rate.

Measure the two ends: one request at a time, then many at once.
""")

code("""
import concurrent.futures as cf

PROMPT = "Write a short paragraph about why people love road trips."
OUT_TOKENS = 128

def one():
    r = post("/chat/completions", {
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": OUT_TOKENS, "temperature": 0.7, **NO_THINKING,
    })
    return r["usage"]["completion_tokens"]

def sweep(concurrency, rounds=1):
    total, t0 = 0, time.time()
    with cf.ThreadPoolExecutor(max_workers=concurrency) as pool:
        for _ in range(rounds):
            total += sum(f.result() for f in [pool.submit(one) for _ in range(concurrency)])
    dt = time.time() - t0
    return total / dt, dt

results = {}
for c in (1, 8, 32):
    tps, dt = sweep(c)
    results[c] = tps
    print(f"{c:3} concurrent  ->  {tps:7.1f} tok/s   (wall {dt:5.2f}s)")
""")

code("""
def per_million_inr(tok_per_sec):
    return INR_PER_HOUR / (tok_per_sec * 3600) * 1_000_000

print(f"{'concurrent':>11} {'tok/s':>9} {'INR/1M':>9} {'USD/1M':>9}")
for c, tps in results.items():
    inr = per_million_inr(tps)
    print(f"{c:>11} {tps:>9.0f} {inr:>9.0f} {inr/INR_PER_USD:>9.2f}")

gain = results[32] / results[1]
print(f"\\n{gain:.1f}x more throughput from 1 to {32} concurrent, on the same card.")
""")

md("""
That multiplier is **continuous batching**, and it is the entire economic case
for self-hosting. The card is the same; the only thing that changed is how busy
it is.

Compare against buying the same model by the token from a hosted provider, and
there is a break-even. Below it, buy the API. Above it, own the GPU.
""")

code("""
HOSTED_USD_PER_M = 2.60      # hosted Qwen3.5-27B, output tokens

break_even_tps = INR_PER_HOUR / (HOSTED_USD_PER_M * INR_PER_USD) * 1_000_000 / 3600
print(f"break-even throughput : {break_even_tps:.0f} tok/s")
print(f"at 1 concurrent       : {results[1]:.0f} tok/s   -> buy the API")
print(f"at 32 concurrent      : {results[32]:.0f} tok/s   -> own the card")
""")

# ---------------------------------------------------------------- demo 2 ----

md("""
---

# Demo 2 · A LangGraph agent on our own model

Four words: **state, nodes, edges, checkpoints.**

| | |
|---|---|
| **State** | the shared notebook every node reads and writes |
| **Node** | a step — call the model, or run a tool |
| **Edge** | what runs next; conditional edges are where loops come from |
| **Checkpointer** | state saved after every step: resume, replay, ask a human |

A pipeline runs fixed steps once, in order. An agent chooses its next step
while it runs. That difference is one conditional edge.
""")

md("""
## 6 · The model, and one real tool

`ChatOpenAI` pointed at our own server. Same two arguments as before.

The tool calls **Open-Meteo** — a real forecast API, free, no key. A hardcoded
string would make the loop easier to read and prove nothing: the point of a
tool is that it returns something the model could not have known. Today's
weather in Chennai is not in any model's weights.
""")

code("""
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

llm = ChatOpenAI(
    base_url=BASE,
    api_key="EMPTY",
    model=MODEL,
    temperature=0,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
""")

code("""
import urllib.parse

# WMO weather codes, the ones you actually see.
WMO = {0: "clear", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
       45: "fog", 48: "rime fog", 51: "light drizzle", 53: "drizzle",
       55: "heavy drizzle", 61: "light rain", 63: "rain", 65: "heavy rain",
       80: "rain showers", 81: "rain showers", 82: "violent rain showers",
       95: "thunderstorm", 96: "thunderstorm with hail"}

def _fetch(url):
    with urllib.request.urlopen(url, timeout=20) as r:
        return json.load(r)

@tool
def get_weather(city: str) -> str:
    \"\"\"Current weather and today's rain chance for a city.\"\"\"
    geo = _fetch("https://geocoding-api.open-meteo.com/v1/search?"
                 + urllib.parse.urlencode({"name": city, "count": 1}))
    if not geo.get("results"):
        return f"No such place: {city}"
    place = geo["results"][0]

    fc = _fetch("https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode({
        "latitude": place["latitude"], "longitude": place["longitude"],
        "current": "temperature_2m,precipitation,weather_code",
        "hourly": "precipitation_probability",
        "forecast_days": 1, "timezone": "auto",
    }))
    now = fc["current"]
    probs = fc["hourly"]["precipitation_probability"]
    times = fc["hourly"]["time"]

    # Only hours still ahead. "Rain at 3am" is not useful advice at 7pm.
    ahead = [i for i, t in enumerate(times) if t >= now["time"]] or list(range(len(times)))
    peak = max(ahead, key=lambda i: probs[i])

    return (f"{place['name']}, {place.get('country','')}: "
            f"{now['temperature_2m']}C, {WMO.get(now['weather_code'], 'unknown')}. "
            f"Highest rain chance left today is {probs[peak]}% around {times[peak][11:16]}.")

print(get_weather.invoke({"city": "Chennai"}))
""")

md("""
That number came from a server, seconds ago. Run the cell again tomorrow and it
changes — which is the whole reason the agent needs the tool.
""")

code("""
llm_with_tools = llm.bind_tools([get_weather])
print("bound:", [t.name for t in [get_weather]])
""")

md("""
## 7 · Two nodes and one conditional edge

`agent` calls the model. `tools` runs whatever it asked for. The conditional
edge asks one question — *did the model request a tool?* — and that single
question is what turns a straight line into a loop.
""")

code("""
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition

def agent(state: MessagesState):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

g = StateGraph(MessagesState)
g.add_node("agent", agent)
g.add_node("tools", ToolNode([get_weather]))

g.add_edge(START, "agent")
g.add_conditional_edges("agent", tools_condition)   # tool call? -> tools, else -> END
g.add_edge("tools", "agent")                        # <- the loop

app = g.compile()
print(app.get_graph().draw_ascii())
""")

md("""
## 8 · Run it, and watch the loop

think → act → observe → answer. Four messages for one question.
""")

code("""
result = app.invoke({"messages": [("user", "Do I need an umbrella in Chennai today?")]})

for m in result["messages"]:
    kind = m.__class__.__name__.replace("Message", "").lower()
    if getattr(m, "tool_calls", None):
        print(f"{kind:9} -> calls {m.tool_calls[0]['name']}({m.tool_calls[0]['args']})")
    else:
        print(f"{kind:9} {str(m.content)[:100]}")
""")

md("""
Read the four lines as the loop:

1. **human** — the question
2. **ai** — decides it needs the weather, and asks for the tool
3. **tool** — the real result comes back
4. **ai** — now it can answer

Nobody wrote "call the weather tool first". The edge offered the option and the
model took it. On a question needing no tool, the same graph goes straight to
END.
""")

code("""
# Same graph, a question that needs no tool. One hop, not three.
plain = app.invoke({"messages": [("user", "What is 17 * 4? Just the number.")]})
for m in plain["messages"]:
    print(f"{m.__class__.__name__.replace('Message','').lower():9} {str(m.content)[:80]}")
""")

md("""
## 9 · Where this goes next

Demo 3 is this same idea with three workers and a supervisor, guardrails on
every tool call, and traces in Phoenix:

```
supervisor -> discovery_agent -> supervisor -> playlist_agent
           -> supervisor -> playback_agent -> supervisor -> END
```

One model. One GPU. Infrastructure you control.
""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = Path(__file__).resolve().parent.parent / "demos.ipynb"
out.write_text(json.dumps(nb, indent=1))
n_code = sum(1 for c in cells if c["cell_type"] == "code")
print(f"wrote {out}  ({len(cells)} cells: {n_code} code, {len(cells)-n_code} markdown)")
