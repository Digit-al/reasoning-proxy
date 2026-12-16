#!/usr/bin/env python3
"""Mock llama.cpp decision model (/v1/systemone) for proxy testing.

Answers the System One format in one forward pass, like
``llama-server --model <decision-model.gguf>`` would:

    {"model": "decision",
     "answers": {
       "task":   {"type": "choice", "choice": "creative|reasoning",
                  "probabilities": {...}, "confidence": 0.9},
       "effort": {"type": "score", "score": 1.0,
                  "legend": {"0": "...", "1": "...", "2": "..."},
                  "probabilities": {...}, "confidence": 0.9}
     },
     "usage": {"input_tokens": 1, "output_tokens": 0}}

The state (proxy conversation) drives the answers, like the real
Kev-4B probes validated on prod:
- contains "poem"/"poème"/"story"/"histoire"/"haiku"/"saga"
        -> task creative,  score 0 (first effort level)
- contains "hard"/"proof"/"debug"/"quantum"/"xhigh"
        -> task reasoning, score 2 (last effort level)
- otherwise (including meta-questions that merely contain the words
  "creative" ou "reasoning")
        -> task reasoning, score 1 (second effort level)

Environment:
- SYS1_CONFIDENCE  task confidence to return (default 0.9); below the
                   proxy's SIDECAR_MIN_CONFIDENCE this exercises the
                   fallback path (T20)
- SYS1_CHOICE      override the task choice answer (e.g. "garbage")
"""
import json
import os

from fastapi import FastAPI, Request

app = FastAPI()
CALLS: list[dict] = []
CONFIDENCE = float(os.environ.get("SYS1_CONFIDENCE", "0.9"))
CHOICE_OVERRIDE = os.environ.get("SYS1_CHOICE", "")


def _answer(state: str, effort_criteria: list[str]) -> dict:
    t = state.lower()
    if any(w in t for w in ("poem", "poème", "haiku", "story", "histoire", "saga")):
        choice, score = "creative", 0.0
    elif any(w in t for w in ("hard", "proof", "debug", "quantum", "xhigh")):
        choice, score = "reasoning", float(max(0, len(effort_criteria) - 1))
    else:
        choice, score = "reasoning", min(1.0, float(max(0, len(effort_criteria) - 2)))
    if CHOICE_OVERRIDE:
        choice = CHOICE_OVERRIDE

    n_eff = max(1, len(effort_criteria))
    score_idx = max(0, min(int(round(score)), n_eff - 1))
    task_rest = (1.0 - CONFIDENCE) / 2.0
    task_probs = {
        "creative": CONFIDENCE if choice == "creative" else task_rest,
        "reasoning": CONFIDENCE if choice == "reasoning" else task_rest,
    }
    return {
        "model": "decision",
        "answers": {
            "task": {
                "type": "choice",
                "choice": choice,
                "probabilities": task_probs,
                "confidence": CONFIDENCE,
            },
            "effort": {
                "type": "score",
                "score": float(score_idx),
                "legend": {
                    str(i): (effort_criteria[i] if i < len(effort_criteria) else f"level {i}")
                    for i in range(n_eff)
                },
                "probabilities": {
                    str(i): (CONFIDENCE if i == score_idx else (1.0 - CONFIDENCE) / max(1, n_eff - 1))
                    for i in range(n_eff)
                },
                "confidence": 0.8,
            },
        },
        "usage": {"input_tokens": 42, "output_tokens": 0},
    }


@app.post("/v1/systemone")
async def systemone(request: Request):
    body = json.loads(await request.body())
    CALLS.append(body)
    state = body.get("state") or ""
    questions = body.get("questions") or {}
    effort_criteria = list((questions.get("effort") or {}).get("criteria") or [])
    return _answer(state, effort_criteria)


@app.get("/calls")
async def calls():
    return {"count": len(CALLS), "last": CALLS[-1] if CALLS else None}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "18093")), log_level="warning")
