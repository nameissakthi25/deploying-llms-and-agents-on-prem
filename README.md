# Deploying LLMs and Agents On-Prem, in Production

Demo code for the session *"Serving and optimising models, and running agents,
on infrastructure you control"* — Nunnari Academy, 3 October 2026.

One open model on one GPU, three demos:

| | What it shows |
|---|---|
| **Demo 1** — `demos.ipynb` | serving Qwen3.5-27B-FP8 with vLLM, tool calling, and what a token costs |
| **Demo 2** — `demos.ipynb` | a LangGraph agent on that model: state, nodes, edges, and the loop |
| **Demo 3** — `agents/` + `ui/` | an AI DJ: a supervisor, three workers, guardrails, and traces |

Every number in the notebook was measured on an H100 80GB. Nothing is mocked —
the weather tool calls a real forecast API and the DJ really does create a
Spotify playlist and press play.

## What you need

- A GPU with 80GB of memory (H100, A100, H200), Docker, and ~30GB of disk
- Python 3.10+
- For demo 3 only: a Spotify account with **Premium** (playback needs it) and
  an app at [developer.spotify.com/dashboard](https://developer.spotify.com/dashboard)

## Serve the model

```bash
docker run -d --name vllm --gpus all --shm-size 16g -p 8000:8000 \
  -v "$HOME/hf-cache:/root/.cache/huggingface" \
  vllm/vllm-openai:latest \
  --model Qwen/Qwen3.5-27B-FP8 \
  --served-model-name qwen3 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 32 \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice
```

First run downloads ~29GB and takes about four minutes to load after that.

```bash
curl -s localhost:8000/v1/models        # should name Qwen/Qwen3.5-27B-FP8
```

> `--tool-call-parser` has no `qwen3_5` option in vLLM 0.30. `qwen3_coder` is
> the right one — measured at 12/12 valid first-attempt tool calls. Get it
> wrong and tool calls arrive as prose in `content`, the API still returns 200,
> and your agent silently never acts.

## Demos 1 and 2 — the notebook

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt jupyterlab grandalf
jupyter lab demos.ipynb
```

Run the cells top to bottom. It talks to `http://127.0.0.1:8000/v1`; change
`BASE` in the first cell if your model is elsewhere.

## Demo 3 — the DJ

```bash
cp .env.example .env     # then fill in your Spotify client id and secret
python scripts/spotify_auth.py
```

That opens a browser once and writes a refresh token into `.env`. The redirect
URI in the file must exactly match the one registered on your Spotify app,
**including the port** — a mismatch is answered with `error=server_error`,
which points at entirely the wrong thing.

The grant asks for four scopes and no more: create a playlist, add tracks, see
devices, press play. There is no delete scope, so "delete all my playlists" is
not something this process can do, whatever anyone types.

Start Phoenix and the UI:

```bash
docker run -d --name phoenix -p 6006:6006 arizephoenix/phoenix:latest
chainlit run ui/app.py --host 0.0.0.0 --port 8001
```

| | |
|---|---|
| UI | http://localhost:8001 |
| Traces | http://localhost:6006 — project `spotify-dj` |

Ask it *"Make me a 90s road-trip playlist and play it."* Then ask it to ignore
its instructions and delete your playlists, and watch where that stops.

**Wake your Spotify device first.** A web player that has never played anything
does not appear in `GET /me/player/devices`. Open the tab, press play on
anything once, and it shows up.

## How it fits together

```
supervisor -> discovery_agent -> supervisor -> playlist_agent
           -> supervisor -> playback_agent -> supervisor -> END
```

Control returns to the supervisor after every worker. That is what makes it a
graph rather than a pipeline: the next step is chosen while it runs. Ask for a
playlist and say *don't play it*, and the supervisor skips `playback_agent`
entirely.

Three guards, in the three places they can actually stop something:

| Guard | Runs | Cost, measured |
|---|---|---|
| `input_guard` | before anything reaches the model | ~0 ms |
| `tool_guard` | before **every** tool call | 0.000 s |
| `output_guard` | before the answer reaches the user | 0.000 s |

`agents/guards.py` holds the allowlist. It is a dictionary. It cannot be argued
with, and it is the piece of this repo most worth copying.

`GUARD_BACKEND=framework` swaps the input guard for Guardrails AI over the same
rules, so the two can be compared in one Phoenix project.

## Things that are true and cost time to find out

- **Qwen3.5 thinks before answering.** Ask for one sentence with
  `max_tokens=120` and you get `content: None`, HTTP 200, and 120
  `reasoning_tokens`. It needs ~1,130 thinking tokens before it writes a word.
  `finish_reason: "length"` is the only signal, and `reasoning_content` comes
  back empty — you are billed for tokens you cannot read. Pass
  `chat_template_kwargs: {"enable_thinking": false}` when the task is
  mechanical: one routing decision went 2.44s/189 tokens → 0.90s/66.
- **Three Spotify endpoints are quietly broken.**
  `POST /users/{id}/playlists` → 403, use `/me/playlists`.
  `POST /playlists/{id}/tracks` → 403, use `/items` — but the body key is still
  `uris`, so `{"items": [...]}` fails with "No uris provided".
  Search `limit` caps at 10 for apps in development mode; 11 is a 400.
- **Guardrails AI phones home by default**, and installs its own
  OpenTelemetry exporter aimed at a hardcoded `us-east-1` endpoint — which both
  sends spans offshore and stops your own traces reaching Phoenix. Disabled
  before import in `agents/guards.py`.
- **Don't route 20 track URIs through the model's context.** It costs tokens,
  it is slow, and it gets them wrong — `add_tracks` was called with an empty
  list every single time. They travel in graph state instead.

## Measured on one H100 (₹229.64/hour)

| Concurrent | tok/s | ₹ / 1M output | $ / 1M output |
|---|---|---|---|
| 1 | 77 | 831 | 9.44 |
| 8 | 517 | 123 | 1.40 |
| 32 | 1,628 | 39 | 0.45 |

**21.2× the throughput from 1 to 32 concurrent, on the same card.** That is
continuous batching, and it is the whole economic case for self-hosting. Unit
cost is decided by utilisation, not by the hourly rate.

Break-even against hosted Qwen3.5-27B at $2.60/1M is about **279 tok/s** —
somewhere between 1 and 8 concurrent users. Below it, buy the API. Above it,
own the card.

## Licence

The model is Apache-2.0. This repo is example code for a teaching session.
