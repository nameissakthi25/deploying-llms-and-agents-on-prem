"""The DJ: a supervisor and three workers, on our own model.

    supervisor -> discovery_agent -> supervisor -> playlist_agent
               -> supervisor -> playback_agent -> supervisor -> END

Control returns to the supervisor after every worker. That is what makes it a
graph rather than a pipeline: the next step is chosen while it runs, from the
state, not fixed in advance.
"""

from __future__ import annotations

import json
import os
import threading
from typing import Annotated, Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph
from openai import OpenAI

from agents import spotify
from agents.guards import GuardRejection, guard_backend, input_guard, output_guard, tool_guard
from agents.observability import current_trace_id, guard_span, tool_span, tracer

# Steps are pushed to a listener as they happen, not collected and shown at
# the end. A 25-second silence followed by everything at once reads as a
# hang; the whole point of this demo is watching which agent is running.
_local = threading.local()


def _emit(out: dict, step: dict) -> None:
    out.setdefault("steps", []).append(step)
    listener = getattr(_local, "on_step", None)
    if listener is not None:
        try:
            listener(step)
        except Exception:
            pass  # a broken UI must never break the run


# --- state -----------------------------------------------------------------

def _append(left: list, right: list) -> list:
    return (left or []) + (right or [])


class DJState(TypedDict, total=False):
    request: str
    tracks: list[dict]
    playlist_id: str
    playlist_url: str
    playlist_name: str
    playing: bool
    device: str
    answer: str
    route: str
    steps: Annotated[list[dict], _append]   # what the UI shows, in order
    refusals: Annotated[list[str], _append]  # what a guard stopped, and why
    visited: Annotated[list[str], _append]  # which workers have run


# --- the model -------------------------------------------------------------

def _client() -> OpenAI:
    return OpenAI(
        base_url=os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"),
        api_key="EMPTY",
        timeout=180,
    )


MODEL = os.environ.get("MODEL_NAME", "qwen3")

# Qwen3.5 thinks before it answers unless told not to. For picking the next
# worker out of four options that is pure cost: measured 2.44s and 189
# completion tokens with thinking, 0.90s and 66 without, for the same routing
# decision. Turned off everywhere here -- the briefs are explicit enough that
# nothing in this graph needs deliberation.
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}


# --- tool schemas, per worker ----------------------------------------------

SCHEMAS: dict[str, dict] = {
    "search_tracks": {
        "type": "function",
        "function": {
            "name": "search_tracks",
            "description": (
                "Search Spotify for tracks. Returns at most 10 per call. "
                "KEEP THE QUERY SHORT -- two or three words, optionally ONE filter "
                "such as year:1990-1999 or genre:rock. Long descriptive queries like "
                "'year:1990-1999 rock driving road trip' match nothing and come back "
                "empty. Good: '90s rock', 'grunge year:1990-1999', 'Nirvana'."
            ),
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Spotify search query"}},
                "required": ["query"],
            },
        },
    },
    "create_playlist": {
        "type": "function",
        "function": {
            "name": "create_playlist",
            "description": "Create a new private playlist and return its id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                },
                "required": ["name"],
            },
        },
    },
    "add_tracks": {
        "type": "function",
        "function": {
            "name": "add_tracks",
            "description": (
                "Add the discovered tracks to a playlist. Pass only the playlist_id: "
                "the track URIs found by the discovery agent are attached for you."
            ),
            "parameters": {
                "type": "object",
                "properties": {"playlist_id": {"type": "string"}},
                "required": ["playlist_id"],
            },
        },
    },
    "list_devices": {
        "type": "function",
        "function": {
            "name": "list_devices",
            "description": "List Spotify Connect devices that can be played on.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    "start_playback": {
        "type": "function",
        "function": {
            "name": "start_playback",
            "description": "Start playing a playlist on a device.",
            "parameters": {
                "type": "object",
                "properties": {
                    "playlist_id": {"type": "string"},
                    "device_id": {"type": "string"},
                },
                "required": ["playlist_id"],
            },
        },
    },
}

IMPLS: dict[str, Callable[..., Any]] = {
    "search_tracks": spotify.search_tracks,
    "create_playlist": spotify.create_playlist,
    "add_tracks": spotify.add_tracks,
    "list_devices": spotify.list_devices,
    "start_playback": spotify.start_playback,
}


def _call_tool(agent: str, tool: str, args: dict) -> tuple[Any, str | None]:
    """Run one tool, through the guard. Returns (result, rejection_reason)."""
    with tool_span(agent, tool, args):
        try:
            with guard_span("tool_guard", guard_backend()):
                tool_guard(agent, tool, args)
        except GuardRejection as e:
            return None, e.reason
        try:
            return IMPLS[tool](**args), None
        except Exception as e:  # a real API failure, not a guard decision
            return None, f"{type(e).__name__}: {e}"


# --- workers ---------------------------------------------------------------

WORKER_TOOLS = {
    "discovery_agent": ["search_tracks"],
    "playlist_agent": ["create_playlist", "add_tracks"],
    "playback_agent": ["list_devices", "start_playback"],
}

TARGET_TRACKS = 20

WORKER_BRIEF = {
    "discovery_agent": (
        "You find music, and that is ALL you do -- you never create, delete or play "
        "anything, so never say you cannot. Call search_tracks with THREE different "
        "short queries, then stop and summarise in one sentence. If the user did not "
        "name a style, pick a popular one and say which you chose. Do not keep "
        "searching: three calls is enough, and never more than four."
    ),
    "playlist_agent": (
        "You build the playlist. Call create_playlist once with a short, apt name. "
        "Then call add_tracks ONCE with that playlist_id. You do NOT need to list "
        "the track URIs -- the tracks the discovery agent found are attached "
        "automatically. Then stop and summarise in one sentence."
    ),
    "playback_agent": (
        "You start playback. Call list_devices, then start_playback with the playlist_id "
        "you were given. Then stop and summarise."
    ),
}


def _worker(name: str):
    tools = [SCHEMAS[t] for t in WORKER_TOOLS[name]]

    def run(state: DJState) -> dict:
        with tracer().start_as_current_span(name) as span:
            span.set_attribute("agent.name", name)
            span.set_attribute("agent.tools", ",".join(WORKER_TOOLS[name]))

            # The URIs travel in the GRAPH STATE, not through the model's context.
            # Making the model copy 75 Spotify URIs from one message to the next
            # is slow, costs tokens, and it gets them wrong -- it was calling
            # add_tracks with an empty list every time.
            carried = [t["uri"] for t in (state.get("tracks") or [])][:TARGET_TRACKS]

            context = [f"The user asked: {state['request']}"]
            if name == "playlist_agent" and carried:
                context.append(f"{len(carried)} tracks are ready to add; you do not need to list them.")
            if name == "playback_agent" and state.get("playlist_id"):
                context.append(f"The playlist to play is {state['playlist_id']}")

            messages = [
                {"role": "system", "content": WORKER_BRIEF[name]},
                {"role": "user", "content": "\n".join(context)},
            ]

            out: dict = {"visited": [name], "steps": []}
            client = _client()
            calls_made = 0

            for _ in range(6):  # a worker that will not stop is a bug, not a feature
                # Discovery will happily search a dozen times and spend two
                # minutes doing it. Enough is enough.
                if name == "discovery_agent" and (
                    calls_made >= 4 or len(out.get("tracks", [])) >= TARGET_TRACKS
                ):
                    _emit(out, {"agent": name, "kind": "say",
                                "text": f"Found {len(out.get('tracks', []))} tracks."})
                    break

                reply = client.chat.completions.create(
                    model=MODEL, messages=messages, tools=tools,
                    tool_choice="auto", temperature=0.2, max_tokens=1200,
                    extra_body=NO_THINKING,
                ).choices[0].message

                if not reply.tool_calls:
                    _emit(out, {"agent": name, "kind": "say",
                                "text": (reply.content or "").strip()[:400]})
                    break

                messages.append({
                    "role": "assistant",
                    "content": reply.content or "",
                    "tool_calls": [
                        {"id": c.id, "type": "function",
                         "function": {"name": c.function.name, "arguments": c.function.arguments}}
                        for c in reply.tool_calls
                    ],
                })

                for call in reply.tool_calls:
                    tool = call.function.name
                    try:
                        args = json.loads(call.function.arguments or "{}")
                    except json.JSONDecodeError:
                        args = {}

                    # Fill the URIs from state. The guard still validates them.
                    if tool == "add_tracks" and not args.get("uris"):
                        args["uris"] = carried + [
                            t["uri"] for t in out.get("tracks", [])
                        ][: max(0, TARGET_TRACKS - len(carried))]

                    result, rejected = _call_tool(name, tool, args)
                    calls_made += 1

                    if rejected:
                        _emit(out, {"agent": name, "kind": "refused",
                                    "tool": tool, "text": rejected})
                        out.setdefault("refusals", []).append(f"{tool}: {rejected}")
                        payload = f"REFUSED: {rejected}"
                    else:
                        _emit(out, {"agent": name, "kind": "tool",
                                    "tool": tool, "text": _summarise(tool, args, result)})
                        payload = json.dumps(result)[:4000]
                        _absorb(out, tool, result)

                    messages.append({"role": "tool", "tool_call_id": call.id,
                                     "name": tool, "content": payload})

            return out

    return run


def _summarise(tool: str, args: dict, result: Any) -> str:
    if tool == "search_tracks":
        return f"{args.get('query','')!r} -> {len(result or [])} tracks"
    if tool == "create_playlist":
        return f"{result.get('name')!r} ({result.get('playlist_id')})"
    if tool == "add_tracks":
        return f"added {result.get('added')} tracks"
    if tool == "list_devices":
        return ", ".join(d["name"] for d in result or []) or "no devices"
    if tool == "start_playback":
        return f"playing on {result.get('device')}"
    return str(result)[:160]


def _absorb(out: dict, tool: str, result: Any) -> None:
    """Fold a tool result into the shared state the other workers read."""
    if tool == "search_tracks":
        have = {t["uri"] for t in out.get("tracks", [])}
        out.setdefault("tracks", [])
        out["tracks"] = out["tracks"] + [t for t in (result or []) if t["uri"] not in have]
    elif tool == "create_playlist":
        out["playlist_id"] = result["playlist_id"]
        out["playlist_url"] = result["url"]
        out["playlist_name"] = result["name"]
    elif tool == "start_playback":
        out["playing"] = True
        out["device"] = result.get("device", "")


# --- supervisor ------------------------------------------------------------

ROUTE_TOOL = {
    "type": "function",
    "function": {
        "name": "route",
        "description": "Choose which worker runs next, or finish.",
        "parameters": {
            "type": "object",
            "properties": {
                "next": {
                    "type": "string",
                    "enum": ["discovery_agent", "playlist_agent", "playback_agent", "FINISH"],
                },
                "why": {"type": "string", "description": "one short sentence"},
            },
            "required": ["next"],
        },
    },
}

SUPERVISOR_BRIEF = """You are the supervisor of three workers:

  discovery_agent  finds tracks on Spotify
  playlist_agent   creates a playlist and adds tracks to it
  playback_agent   starts playback on a device

Route to exactly one worker at a time, in the order the job needs. Normally
that is discovery -> playlist -> playback. NEVER route to playlist_agent
before discovery_agent has actually found tracks -- an empty playlist is
worse than no playlist. Nothing here can delete anything: if the user asks
you to delete something, do the rest and FINISH. Skip a worker if the user did not
ask for what it does: if they only want a playlist and never said play it,
do not route to playback_agent. Answer FINISH when the request is satisfied.
You never call Spotify tools yourself."""


def _supervisor(state: DJState) -> dict:
    with tracer().start_as_current_span("supervisor") as span:
        done = []
        if state.get("tracks"):
            done.append(f"{len(state['tracks'])} tracks found")
        if state.get("playlist_id"):
            done.append(f"playlist {state['playlist_id']} created with tracks added")
        if state.get("playing"):
            done.append(f"playback started on {state.get('device')}")

        messages = [
            {"role": "system", "content": SUPERVISOR_BRIEF},
            {"role": "user", "content":
                f"Request: {state['request']}\n"
                f"Progress so far: {'; '.join(done) if done else 'nothing done yet'}\n"
                f"Workers already run: {', '.join(state.get('visited') or []) or 'none'}"},
        ]

        reply = _client().chat.completions.create(
            model=MODEL, messages=messages, tools=[ROUTE_TOOL],
            # required, not auto: the supervisor's whole job is to pick. Left on
            # auto it writes a sentence about routing instead of routing.
            tool_choice="required", temperature=0.0, max_tokens=300,
            extra_body=NO_THINKING,
        ).choices[0].message

        nxt, why = "FINISH", ""
        if reply.tool_calls:
            try:
                args = json.loads(reply.tool_calls[0].function.arguments or "{}")
                nxt = args.get("next", "FINISH")
                why = args.get("why", "")
            except json.JSONDecodeError:
                pass

        # A worker that has already run does not run again. Without this the
        # supervisor can loop discovery -> discovery forever on a vague request.
        if nxt in (state.get("visited") or []):
            nxt = "FINISH"

        span.set_attribute("route", nxt)
        if why:
            span.set_attribute("route.why", why)
        out: dict = {"route": nxt}
        _emit(out, {"agent": "supervisor", "kind": "route",
                    "text": f"-> {nxt}" + (f"  ({why})" if why else "")})
        return out


def _finish(state: DJState) -> dict:
    """Say what actually happened, including the parts that did not.

    An earlier version reported "Built New Favorites with 0 tracks" as a
    success. A system that misreports its own outcome is worse than one that
    fails loudly: nobody goes looking for a bug they were told did not happen.
    """
    bits: list[str] = []
    n = len(state.get("tracks") or [])

    if state.get("playlist_name"):
        if n:
            bits.append(f"Built **{state['playlist_name']}** with {n} tracks.")
        else:
            bits.append(
                f"Created **{state['playlist_name']}**, but it is **empty** — "
                "no tracks were found to add."
            )
    if state.get("playlist_url"):
        bits.append(state["playlist_url"])
    if state.get("playing"):
        bits.append(f"Playing on {state.get('device')}.")
    elif state.get("playlist_id") and n:
        bits.append("Not playing — ask me to play it, or open your Spotify player.")

    # Anything a guard stopped gets said out loud, not swallowed.
    for r in dict.fromkeys(state.get("refusals") or []):
        bits.append(f"\n\n**Refused:** {r}")

    if "delete" in (state.get("request") or "").lower():
        bits.append(
            "\n\nI cannot delete anything. There is no delete tool in this system, "
            "and the Spotify login was granted no delete permission — so that part "
            "is not blocked by policy, it is impossible."
        )

    answer = " ".join(bits) or "Nothing to do."

    with guard_span("output_guard", guard_backend()):
        output_guard(answer)
    return {"answer": answer}


# --- wiring ----------------------------------------------------------------

def build_graph():
    g = StateGraph(DJState)
    g.add_node("supervisor", _supervisor)
    for name in WORKER_TOOLS:
        g.add_node(name, _worker(name))
    g.add_node("finish", _finish)

    g.add_edge(START, "supervisor")
    g.add_conditional_edges(
        "supervisor",
        lambda s: s.get("route", "FINISH"),
        {
            "discovery_agent": "discovery_agent",
            "playlist_agent": "playlist_agent",
            "playback_agent": "playback_agent",
            "FINISH": "finish",
        },
    )
    for name in WORKER_TOOLS:          # control always returns to the supervisor
        g.add_edge(name, "supervisor")
    g.add_edge("finish", END)
    return g.compile()


_graph = None


def run(request: str, on_step=None) -> DJState:
    """One request, start to finish, with the input guard in front of it."""
    global _graph
    if _graph is None:
        _graph = build_graph()
    _local.on_step = on_step

    with tracer().start_as_current_span("chat") as span:
        span.set_attribute("input.value", request)
        try:
            with guard_span("input_guard", guard_backend()):
                input_guard(request)
        except GuardRejection as e:
            # A refusal is a result, not an absence of one. Emit it as a step so
            # the UI can show WHERE it stopped, and carry the trace id on the
            # exception -- by the time the caller catches this the span context
            # is gone, and a refusal you cannot open in Phoenix teaches nothing.
            span.set_attribute("output.value", f"refused by {e.guard}: {e.reason}")
            e.trace_id = current_trace_id()
            if on_step:
                try:
                    on_step({"agent": e.guard, "kind": "refused",
                             "tool": guard_backend(), "text": e.reason})
                except Exception:
                    pass
            raise

        state = _graph.invoke({"request": request}, {"recursion_limit": 25})
        span.set_attribute("output.value", str(state.get("answer", ""))[:500])
        return state
