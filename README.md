# Velo Verde starter

Turn your design canvas into a running agent.

## Setup (Python 3.11+)

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

    uv sync                          # creates .venv and installs everything from uv.lock

Prefix commands with `uv run` (or activate `.venv` yourself).

With a Gemini key:

    export GOOGLE_API_KEY=...        # PowerShell: $env:GOOGLE_API_KEY="..."

No key? Everything still runs with a scripted stand-in model.

## The mental model

Code owns the route. The model gets one narrow job. Money and email sit behind code.
If your canvas disagrees, follow your canvas and be ready to say why.

## Your canvas, in code (`agent.py`)

| Canvas | Where | TODO |
|---|---|---|
| 1 Control flow | `route`, `build_graph` | 1 |
| 2 Tool boundaries | `AGENT_TOOLS` | 2 |
| 3 State and memory | `State`, checkpointer | 3 |
| 4 Guardrails | `check_draft`, `MAX_MODEL_CALLS` | 4 |
| 5 Human approval | `needs_approval`, `approval` | 5 |
| 6 Failure and evaluation | `act`, `test_agent.py` | 6, plus your own test |

## Suggested order

You have about 30 minutes. Do the core first; the stretch TODOs are for fast groups or for later.

**Core**

1. `uv run run.py A` (it escalates: that is the safe default)
2. TODO 1, then run A and E
3. TODO 2, then run C
4. TODO 4, then TODO 5 (in that order), then run B and D
5. `uv run pytest`

**Stretch**

6. TODO 3: B is now waiting for a yes. What must the agent remember while it waits?
7. TODO 6: what happens when sending fails?
8. `uv run pytest` again

The tests encode the example rules. Some pass at the start only because nothing is sent yet. After the core, one test still fails: the failed action test, which is TODO 6.

## Solution

`solution/agent.py` holds one reference answer for every TODO, following the example canvas.
Try it yourself first. To run it instead of your own agent:

    AGENT=solution.agent uv run run.py
    AGENT=solution.agent uv run pytest

## Stretch goals

1. Swap `InMemorySaver` for a persistent checkpointer, so an approval survives a restart.
2. Send a holding reply when nobody approves in time.
3. Run email D with a Gemini key. Does the reply pass your language check?
4. Print every step of the graph, so you can see why the agent did what it did.
