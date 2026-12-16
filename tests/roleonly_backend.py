"""Backend mimicking llama.cpp's stream-open behaviour, used to
regression-test the TTFT measured at the first REAL token:

1. the SSE stream is opened (and the opening role-only chunk
   ``delta.role + content: ""`` emitted) BEFORE prefill starts —
   that chunk is NOT a token;
2. keepalive comments flow while prefill runs (PREFILL_DELAY seconds,
   mimicking a slow-prefill model such as GLM);
3. the first REAL token arrives, GLM-style thinking:
   - ``delta.reasoning_content`` by default (llama.cpp
     --reasoning-format auto), or
   - ``delta.reasoning`` when the request URL carries ``?mode=reasoning``
     (Open WebUI style);
4. then visible content, then the usual end of stream.

The routing block must stay open through 1. and 2. and close only on 3.
"""
import asyncio
import json
import os
import time

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

app = FastAPI()
PORT = int(os.environ.get("PORT", "18091"))
PREFILL_DELAY = float(os.environ.get("PREFILL_DELAY", "1.0"))


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = json.loads(await request.body())
    mode = request.query_params.get("mode", "reasoning_content")
    think_key = "reasoning" if mode == "reasoning" else "reasoning_content"

    def chunk(delta: dict) -> str:
        return "data: " + json.dumps(
            {
                "id": "chatcmpl-roleonly-1",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": body.get("model", "Main"),
                "choices": [
                    {"index": 0, "delta": delta, "finish_reason": None}
                ],
            },
            ensure_ascii=False,
        ) + "\n\n"

    async def gen():
        # 1. opening role-only chunk: stream opened BEFORE prefill
        yield chunk({"role": "assistant", "content": ""})
        # 2. keepalives while prefill runs (seconds on slow-prefill models)
        await asyncio.sleep(PREFILL_DELAY)
        yield ": keepalive\n\n"
        yield ": keepalive\n\n"
        # 3. FIRST REAL token: GLM-style thinking (field per ?mode=)
        yield chunk({think_key: "*pense*"})
        # 4. visible content, then the usual end of stream
        yield chunk({"content": "Bonjour"})
        yield "data: [DONE]\n\n"

    if body.get("stream"):
        return StreamingResponse(gen(), media_type="text/event-stream")
    return {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
