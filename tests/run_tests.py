#!/usr/bin/env python3
"""End-to-end tests for the reasoning-effort proxy (no pytest needed)."""
import json
import os
import re
import signal
import subprocess
import sys
import time

import httpx

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

PROXY_PORT, BACKEND_PORT, SIDECAR_PORT, CREATIVE_PORT = 18080, 18081, 18082, 18083
BASE = f"http://127.0.0.1:{PROXY_PORT}"
# T16/T17 scenario: llama.cpp-style stream open (role-only chunk +
# keepalives BEFORE the first real token), on its own ports
RO_PROXY_PORT, RO_BACKEND_PORT, RO_SIDECAR_PORT = 18090, 18091, 18092
# T19/T20 scenario: llama.cpp decision-model sidecar (/v1/systemone) on
# its own ports (mock + two proxy setups: trusted / low confidence)
SYS1_PORT, DM_PROXY_PORT, DM_BACKEND_PORT = 18093, 18094, 18095
SYS1LC_PORT, LC_PROXY_PORT, LC_BACKEND_PORT = 18096, 18097, 18098

procs: list[subprocess.Popen] = []
failures: list[str] = []


def check(name: str, cond: bool, detail: str = ""):
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {name}" + (f" — {detail}" if not cond else ""))
    if not cond:
        failures.append(name)


def wait_port(port: int, timeout: float = 15.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            httpx.get(f"http://127.0.0.1:{port}/", timeout=1.0)
        except httpx.ConnectError:
            time.sleep(0.3)
            continue
        except Exception:
            return True  # something is listening
        else:
            return True
    return False


def start(name: str, script: str, env: dict, port: int):
    p = subprocess.Popen(
        [sys.executable, script],
        env={**os.environ, **env},
        cwd=HERE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    procs.append(p)
    assert wait_port(port), f"{name} did not come up on :{port}"
    print(f"  started {name} on :{port}")


def kill_all():
    for p in procs:
        try:
            p.send_signal(signal.SIGTERM)
        except Exception:
            pass
    for p in procs:
        p.wait(timeout=5)


def sse_reasoning(text: str) -> list[str]:
    """Collect every delta.reasoning value from an SSE stream body."""
    out = []
    for line in text.splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[6:]
        if payload.strip() == "[DONE]":
            continue
        try:
            data = json.loads(payload)
        except Exception:
            continue
        for ch in data.get("choices") or []:
            r = (ch.get("delta") or {}).get("reasoning")
            if isinstance(r, str):
                out.append(r)
    return out


def main() -> int:
    print("== starting mocks + proxy ==")
    start("sidecar", "mock_sidecar.py", {"PORT": str(SIDECAR_PORT)}, SIDECAR_PORT)
    start(
        "backend",
        "mock_backend.py",
        {"PORT": str(BACKEND_PORT), "MODEL_ID": "mock-model"},
        BACKEND_PORT,
    )
    start(
        "creative-backend",
        "mock_backend.py",
        {"PORT": str(CREATIVE_PORT), "MODEL_ID": "creative-llm"},
        CREATIVE_PORT,
    )
    start(
        "proxy",
        os.path.join(ROOT, "proxy.py"),
        {
            "PROXY_PORT": str(PROXY_PORT),
            "LLAMA_BACKEND": f"http://127.0.0.1:{BACKEND_PORT}",
            "SIDECAR_BASE_URL": f"http://127.0.0.1:{SIDECAR_PORT}/v1",
            "SIDECAR_MODEL": "sidecar-mini",
            "SIDECAR_TIMEOUT": "5",
            "EFFORTS": "low medium xhigh",
            "CREATIVE_EFFORTS": "low medium high",
            "CREATIVE_BACKEND": f"http://127.0.0.1:{CREATIVE_PORT}",
            "CREATIVE_MODEL": "creative-llm",
            "DEFAULT_REASONING_EFFORT": "medium",
        },
        PROXY_PORT,
    )
    client = httpx.Client(timeout=30)

    # ---- T1: no effort, streaming -> sidecar decides, body injected ----
    print("\n== T1: no effort provided (streaming) -> sidecar decides ==")
    r = client.post(
        f"{BASE}/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Explain quantum entanglement step by step"}], "stream": True},
    )
    text = r.text
    check("T1 status 200", r.status_code == 200, str(r.status_code))
    check("T1 SSE contains [DONE]", "data: [DONE]" in text)
    check("T1 stream contains model echo", "hello" in text)
    # routing decision: announced in the reasoning box before the backend chunks
    reasoning = "".join(sse_reasoning(text))
    check(
        "T1 effort announced in reasoning",
        "===== CHOIX DU ROUTEUR =====" in reasoning and "xhigh" in reasoning,
        reasoning[:200],
    )
    check(
        "T1 routing block shows task and sidecar origin",
        "T\u00e2che: reasoning" in reasoning and "sidecar" in reasoning,
        reasoning[:200],
    )
    check(
        "T1 routing block closed with TTFT",
        "TTFT:" in reasoning and "===== FIN =====" in reasoning,
        reasoning[-200:],
    )

    sidecar_calls = client.get(f"http://127.0.0.1:{SIDECAR_PORT}/calls").json()
    check("T1 sidecar consulted once", sidecar_calls["count"] == 1, str(sidecar_calls["count"]))
    check(
        "T1 sidecar saw the prompt",
        "quantum entanglement" in json.dumps(sidecar_calls["last"]),
    )
    received = client.get(f"http://127.0.0.1:{BACKEND_PORT}/received").json()["bodies"]
    last = received[-1]
    check(
        "T1 effort injected in chat_template_kwargs",
        (last.get("chat_template_kwargs") or {}).get("reasoning_effort") == "xhigh",
        json.dumps(last.get("chat_template_kwargs")),
    )
    # the sidecar prompt (loaded from sidecar_prompt.txt) must have been
    # filled with the configured efforts and sent as system message
    sidecar_sys = (sidecar_calls["last"].get("messages") or [{}])[0].get("content", "")
    check("T1 sidecar prompt from file with efforts", "xhigh" in sidecar_sys and "{efforts}" not in sidecar_sys, sidecar_sys[:120])
    check("T1 stream flag preserved", last.get("stream") is True)
    # the sidecar request must disable thinking so a reasoning model
    # answers directly whether it runs with --reasoning on or off
    sidecar_ctk = sidecar_calls["last"].get("chat_template_kwargs") or {}
    check(
        "T1 sidecar gets enable_thinking=false",
        sidecar_ctk.get("enable_thinking") is False,
        json.dumps(sidecar_calls["last"].get("chat_template_kwargs")),
    )

    # ---- T2: client sends effort via chat_template_kwargs -> as-is ----
    print("\n== T2: client provides reasoning_effort in chat_template_kwargs -> as-is ==")
    r = client.post(
        f"{BASE}/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
            "chat_template_kwargs": {"reasoning_effort": "low", "other_kwarg": 42},
        },
    )
    check("T2 status 200", r.status_code == 200)
    check("T2 response passthrough", r.json()["choices"][0]["message"]["content"].startswith("answer"))
    sidecar_calls = client.get(f"http://127.0.0.1:{SIDECAR_PORT}/calls").json()
    check("T2 sidecar NOT consulted", sidecar_calls["count"] == 1, str(sidecar_calls["count"]))
    received = client.get(f"http://127.0.0.1:{BACKEND_PORT}/received").json()["bodies"]
    last = received[-1]
    check("T2 effort untouched", last["chat_template_kwargs"]["reasoning_effort"] == "low")
    check("T2 other kwargs preserved", last["chat_template_kwargs"]["other_kwarg"] == 42)

    # ---- T3: no effort, non-streaming -> injection + JSON passthrough ----
    print("\n== T3: no effort provided (non-streaming) ==")
    r = client.post(
        f"{BASE}/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "2+2?"}], "stream": False},
    )
    check("T3 status 200", r.status_code == 200)
    body = r.json()
    check("T3 response JSON intact", body.get("object") == "chat.completion")
    received = client.get(f"http://127.0.0.1:{BACKEND_PORT}/received").json()["bodies"]
    # mock sidecar: "2+2?" has no hard/creative keyword -> medium
    check("T3 effort injected", received[-1].get("chat_template_kwargs", {}).get("reasoning_effort") == "medium")

    # ---- T4: tools are preserved ----
    print("\n== T4: tools passthrough ==")
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
    r = client.post(
        f"{BASE}/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "weather in Paris?"}],
            "stream": False,
            "tools": tools,
            "tool_choice": "auto",
        },
    )
    check("T4 status 200", r.status_code == 200)
    received = client.get(f"http://127.0.0.1:{BACKEND_PORT}/received").json()["bodies"]
    check("T4 tools preserved", received[-1].get("tools") == tools)
    check("T4 tool_choice preserved", received[-1].get("tool_choice") == "auto")

    # ---- T5: /v1/models passthrough ----
    print("\n== T5: GET /v1/models passthrough ==")
    r = client.get(f"{BASE}/v1/models")
    check("T5 status 200", r.status_code == 200, str(r.status_code))
    check("T5 models list", any(m["id"] == "mock-model" for m in r.json()["data"]))

    # ---- T6: top-level client effort -> as-is (no sidecar) ----
    print("\n== T6: top-level reasoning_effort -> as-is ==")
    before = client.get(f"http://127.0.0.1:{SIDECAR_PORT}/calls").json()["count"]
    r = client.post(
        f"{BASE}/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hi"}], "stream": False, "reasoning_effort": "high"},
    )
    check("T6 status 200", r.status_code == 200)
    after = client.get(f"http://127.0.0.1:{SIDECAR_PORT}/calls").json()["count"]
    check("T6 sidecar NOT consulted", before == after, f"{before} -> {after}")
    received = client.get(f"http://127.0.0.1:{BACKEND_PORT}/received").json()["bodies"]
    check("T6 effort forwarded", received[-1].get("reasoning_effort") == "high")
    # client-provided effort is echoed in the reasoning box
    r6 = client.post(
        f"{BASE}/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hi"}], "stream": True, "reasoning_effort": "high"},
    )
    check("T6 echo status 200", r6.status_code == 200)
    r6_reasoning = "".join(sse_reasoning(r6.text))
    check(
        "T6 client effort echoed in reasoning",
        "Effort: high" in r6_reasoning,
        r6_reasoning[:200],
    )
    check(
        "T6 router block present in reasoning",
        "===== CHOIX DU ROUTEUR =====" in r6_reasoning,
        r6_reasoning[:200],
    )
    check(
        "T6 router block shows client origin",
        "spécifié par le client" in r6_reasoning,
        r6_reasoning[:200],
    )

    # ---- T7: enable_thinking=false -> as-is (no sidecar, no injection) ----
    print("\n== T7: enable_thinking=false -> prompt forwarded as-is ==")
    before = client.get(f"http://127.0.0.1:{SIDECAR_PORT}/calls").json()["count"]
    r = client.post(
        f"{BASE}/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "a hard math proof question"}],
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    check("T7 status 200", r.status_code == 200, str(r.status_code))
    after = client.get(f"http://127.0.0.1:{SIDECAR_PORT}/calls").json()["count"]
    check("T7 sidecar NOT consulted", before == after, f"{before} -> {after}")
    received = client.get(f"http://127.0.0.1:{BACKEND_PORT}/received").json()["bodies"]
    last = received[-1]
    check(
        "T7 no reasoning_effort injected",
        "reasoning_effort" not in (last.get("chat_template_kwargs") or {}),
        json.dumps(last.get("chat_template_kwargs")),
    )
    check(
        "T7 enable_thinking preserved",
        (last.get("chat_template_kwargs") or {}).get("enable_thinking") is False,
        json.dumps(last.get("chat_template_kwargs")),
    )
    check("T7 prompt untouched", last["messages"][0]["content"] == "a hard math proof question")
    # enable_thinking=false: no effort notification at all
    r7s = client.post(
        f"{BASE}/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "a hard math proof question"}],
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    check("T7s stream 200", r7s.status_code == 200)
    check(
        "T7s no reasoning announcement (thinking disabled)",
        sse_reasoning(r7s.text) == [],
        str(sse_reasoning(r7s.text)),
    )

    # ---- T8: GET /models -> models reported as loaded (OWUI green dot) ----
    print("\n== T8: GET /models management list -> status loaded injected ==")
    r = client.get(f"{BASE}/models")
    check("T8 status 200", r.status_code == 200, str(r.status_code))
    mgmt = {m["model"]: m for m in r.json()["data"]}
    check(
        "T8 model without status gets status.loaded",
        (mgmt.get("mock-model") or {}).get("status") == {"value": "loaded"},
        json.dumps(mgmt.get("mock-model")),
    )
    check(
        "T8 explicit status not overwritten",
        (mgmt.get("mock-model-2") or {}).get("status", {}).get("value") == "unloaded",
        json.dumps(mgmt.get("mock-model-2")),
    )
    # /v1/models is enriched too -> green dot even with provider "default"
    r = client.get(f"{BASE}/v1/models")
    v1m = r.json()["data"][0]
    check("T8 /v1/models marked loaded", v1m.get("loaded") is True, json.dumps(v1m))
    check("T8 /v1/models status loaded", (v1m.get("status") or {}).get("value") == "loaded")
    check(
        "T8 unloaded model -> loaded false",
        (mgmt.get("mock-model-2") or {}).get("loaded") is False,
        json.dumps(mgmt.get("mock-model-2")),
    )

    # ---- T11: creative task -> routed to creative backend ----
    print("\n== T11: creative task -> creative backend + creative effort ==")
    n_backend = client.get(f"http://127.0.0.1:{BACKEND_PORT}/received").json()["bodies"]
    n_creative = client.get(f"http://127.0.0.1:{CREATIVE_PORT}/received").json()["bodies"]
    r = client.post(
        f"{BASE}/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Write a creative poem about the sea"}], "stream": False},
    )
    check("T11 status 200", r.status_code == 200, str(r.status_code))
    n_backend2 = client.get(f"http://127.0.0.1:{BACKEND_PORT}/received").json()["bodies"]
    n_creative2 = client.get(f"http://127.0.0.1:{CREATIVE_PORT}/received").json()["bodies"]
    check("T11 main backend untouched", len(n_backend2) == len(n_backend))
    check("T11 creative backend received the request", len(n_creative2) == len(n_creative) + 1, f"{len(n_creative)} -> {len(n_creative2)}")
    last_creative = n_creative2[-1] if n_creative2 else {}
    check(
        "T11 creative model name substituted",
        last_creative.get("model") == "creative-llm",
        json.dumps(last_creative.get("model")),
    )
    check(
        "T11 creative effort injected",
        (last_creative.get("chat_template_kwargs") or {}).get("reasoning_effort") == "low",
        json.dumps(last_creative.get("chat_template_kwargs")),
    )

    # ---- T12: creative effort scale mapping (high -> creative, xhigh -> reasoning) ----
    print("\n== T12: effort scales per task type ==")
    # creative task with an effort that only exists on the reasoning scale
    # must be mapped onto the creative scale (xhigh -> high).
    r = client.post(
        f"{BASE}/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Write an epic creative saga about dragons"}], "stream": False},
    )
    check("T12 status 200", r.status_code == 200, str(r.status_code))
    n_creative3 = client.get(f"http://127.0.0.1:{CREATIVE_PORT}/received").json()["bodies"]
    check(
        "T12 creative effort on creative scale",
        (n_creative3[-1].get("chat_template_kwargs") or {}).get("reasoning_effort") in ("low", "medium", "high"),
        json.dumps(n_creative3[-1].get("chat_template_kwargs")),
    )
    # reasoning task with a creative-scale effort maps onto the reasoning scale.
    r = client.post(
        f"{BASE}/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Explain quantum entanglement"}], "stream": False},
    )
    check("T13 status 200", r.status_code == 200, str(r.status_code))
    n_backend3 = client.get(f"http://127.0.0.1:{BACKEND_PORT}/received").json()["bodies"]
    check(
        "T13 reasoning effort on reasoning scale",
        (n_backend3[-1].get("chat_template_kwargs") or {}).get("reasoning_effort") in ("low", "medium", "xhigh"),
        json.dumps(n_backend3[-1].get("chat_template_kwargs")),
    )

    # ---- T14: creative backend down -> transparent fallback to main ----
    print("\n== T14: creative backend dead -> fallback to main backend ==")
    creative_proc = procs[2]  # started third
    creative_proc.send_signal(signal.SIGTERM)
    creative_proc.wait(timeout=5)
    r = client.post(
        f"{BASE}/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Write a creative poem about the sea"}], "stream": False},
    )
    check("T14 status 200 (main backend rescued the task)", r.status_code == 200, str(r.status_code))
    n_backend4 = client.get(f"http://127.0.0.1:{BACKEND_PORT}/received").json()["bodies"]
    check(
        "T14 main backend received the creative task",
        n_backend4[-1]["messages"][0]["content"] == "Write a creative poem about the sea",
        n_backend4[-1]["messages"][0]["content"][:80],
    )
    check(
        "T14 effort mapped to reasoning scale",
        (n_backend4[-1].get("chat_template_kwargs") or {}).get("reasoning_effort") in ("low", "medium", "xhigh"),
        json.dumps(n_backend4[-1].get("chat_template_kwargs")),
    )
    # streaming: the fallback is clearly reported in the routing block
    r14s = client.post(
        f"{BASE}/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Write a creative poem about the sea"}], "stream": True},
    )
    check("T14s status 200", r14s.status_code == 200, str(r14s.status_code))
    r14s_reasoning = "".join(sse_reasoning(r14s.text))
    check(
        "T14s fallback clearly reported in routing block",
        "===== CHOIX DU ROUTEUR =====" in r14s_reasoning
        and "indisponible" in r14s_reasoning
        and "repli sur le backend principal" in r14s_reasoning,
        r14s_reasoning[-300:],
    )
    check(
        "T14s fallback block shows main backend URL",
        f"http://127.0.0.1:{BACKEND_PORT}" in r14s_reasoning,
        r14s_reasoning[-300:],
    )

    # ---- T15: routing block stripped from the history before forwarding ----
    # Open WebUI resends the assistant's reasoning (which contains the
    # proxy's injected routing block) on the next turn. The proxy must
    # remove it so the backend LLM never sees it — otherwise thinking
    # models imitate the block (duplicate "choice of router" with a
    # made-up TTFT).
    print("\n== T15: routing block stripped from history (invisible to the LLM) ==")
    routing_block = (
        "\n===== CHOIX DU ROUTEUR =====\n"
        "T\u00e2che: reasoning\n"
        "Effort: low (\u00e9chelle raisonnement)\n"
        "D\u00e9cision: sidecar (LLM d'analyse)\n"
        f"Backend: http://127.0.0.1:{BACKEND_PORT}/v1/chat/completions\n"
        "\nTTFT: 22.60 s\n"
        "===== FIN =====\n"
    )
    r15 = client.post(
        f"{BASE}/v1/chat/completions",
        json={
            "messages": [
                {"role": "user", "content": "quelle est la capitale de la France ?"},
                {
                    "role": "assistant",
                    "content": "La capitale de la France est Paris.",
                    "reasoning": routing_block + "Je r\u00e9ponds simplement : Paris.",
                },
                {"role": "user", "content": "et de l'Italie ?"},
            ],
            "stream": True,
        },
    )
    check("T15 status 200", r15.status_code == 200, str(r15.status_code))
    received15 = client.get(f"http://127.0.0.1:{BACKEND_PORT}/received").json()["bodies"][-1]
    assistant15 = next(m for m in received15["messages"] if m.get("role") == "assistant")
    check(
        "T15 routing block stripped from assistant reasoning",
        "===== CHOIX DU ROUTEUR =====" not in assistant15.get("reasoning", ""),
        assistant15.get("reasoning", "")[:120],
    )
    check(
        "T15 model's own reasoning preserved",
        "Je r\u00e9ponds simplement : Paris." in assistant15.get("reasoning", ""),
        assistant15.get("reasoning", ""),
    )
    # the block must still be announced on the CURRENT turn (visible to the
    # user, invisible to the LLM)
    r15_reasoning = "".join(sse_reasoning(r15.text))
    check(
        "T15 routing block still announced on the current turn",
        "===== CHOIX DU ROUTEUR =====" in r15_reasoning,
        r15_reasoning[:200],
    )

    # ---- T16/T17: llama.cpp stream-open behaviour (role-only chunk +
    # keepalives BEFORE the first real token, as with slow-prefill models
    # such as GLM): the routing block must stay open through the opening
    # chunk and the keepalives, and the TTFT must be measured at the first
    # REAL token (GLM-style thinking), not at the stream open. ----
    print("\n== T16: opening role-only chunk + keepalives do NOT close the block ==")
    start(
        "roleonly-backend",
        "roleonly_backend.py",
        {"PORT": str(RO_BACKEND_PORT), "PREFILL_DELAY": "1.0"},
        RO_BACKEND_PORT,
    )
    start("sidecar-2", "mock_sidecar.py", {"PORT": str(RO_SIDECAR_PORT)}, RO_SIDECAR_PORT)
    start(
        "proxy-2",
        os.path.join(ROOT, "proxy.py"),
        {
            "PROXY_PORT": str(RO_PROXY_PORT),
            "LLAMA_BACKEND": f"http://127.0.0.1:{RO_BACKEND_PORT}",
            "SIDECAR_BASE_URL": f"http://127.0.0.1:{RO_SIDECAR_PORT}/v1",
            "SIDECAR_MODEL": "sidecar-mini",
            "SIDECAR_TIMEOUT": "5",
            "EFFORTS": "low medium xhigh",
        },
        RO_PROXY_PORT,
    )
    client16 = httpx.Client(timeout=30)

    def sse_events(text: str) -> list[tuple[str, object]]:
        """Ordered (kind, info) markers of an SSE body, kind being one of:
        keepalive / announce / close / open / token_reasoning /
        token_content / done. The close event carries the TTFT value."""
        events: list[tuple[str, object]] = []
        for line in text.splitlines():
            if line.startswith(":"):
                events.append(("keepalive", None))
                continue
            if not line.startswith("data: "):
                continue
            payload = line[6:].strip()
            if payload == "[DONE]":
                events.append(("done", None))
                continue
            try:
                d = json.loads(payload)
            except Exception:
                continue
            if str(d.get("id", "")).startswith("rproxy-"):
                reasoning = "".join(
                    (c.get("delta") or {}).get("reasoning", "")
                    for c in d.get("choices") or []
                )
                if "===== FIN =====" in reasoning:
                    m = re.search(r"TTFT:\s*([0-9.]+)\s*s", reasoning)
                    events.append(("close", float(m.group(1)) if m else None))
                else:
                    events.append(("announce", None))
                continue
            delta = {}
            for c in d.get("choices") or []:
                if isinstance(c, dict) and isinstance(c.get("delta"), dict):
                    delta = c["delta"]
                    break
            if delta.get("role") == "assistant" and delta.get("content") == "":
                events.append(("open", None))
            elif "reasoning_content" in delta:
                events.append(("token_reasoning", delta["reasoning_content"]))
            elif delta.get("reasoning"):
                events.append(("token_reasoning", delta["reasoning"]))
            elif delta.get("content"):
                events.append(("token_content", delta["content"]))
            else:
                events.append(("other", None))
        return events

    r16 = client16.post(
        f"http://127.0.0.1:{RO_PROXY_PORT}/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "a deep quantum question"}], "stream": True},
    )
    ev16 = sse_events(r16.text)
    kinds16 = [k for k, _ in ev16]
    check("T16 status 200", r16.status_code == 200, str(r16.status_code))
    check(
        "T16 routing block announced and closed",
        "announce" in kinds16 and "close" in kinds16,
        str(kinds16),
    )
    check("T16 opening role-only chunk forwarded", "open" in kinds16, str(kinds16))
    check("T16 keepalives forwarded", kinds16.count("keepalive") == 2, str(kinds16))
    i_open16 = kinds16.index("open")
    i_keep16 = kinds16.index("keepalive")
    i_close16 = kinds16.index("close")
    i_think16 = kinds16.index("token_reasoning")
    i_content16 = kinds16.index("token_content")
    check(
        "T16 close AFTER keepalives, BEFORE the first real token",
        i_open16 < i_keep16 < i_close16 < i_think16 < i_content16,
        str(kinds16),
    )
    ttft16 = ev16[i_close16][1]
    check(
        "T16 TTFT measured at the first real token (>= prefill delay)",
        isinstance(ttft16, float) and ttft16 >= 0.8,
        f"ttft={ttft16}",
    )
    reasoning16 = [v for k, v in ev16 if k == "token_reasoning"]
    content16 = [v for k, v in ev16 if k == "token_content"]
    check("T16 GLM thinking forwarded intact", "*pense*" in reasoning16, str(reasoning16))
    check("T16 content forwarded intact", "Bonjour" in content16, str(content16))

    # Same backend, first token via delta.reasoning (Open WebUI style):
    # the block must close there too, at the same place.
    print("\n== T17: first token via delta.reasoning also closes the block ==")
    r17 = client16.post(
        f"http://127.0.0.1:{RO_PROXY_PORT}/v1/chat/completions?mode=reasoning",
        json={"messages": [{"role": "user", "content": "a deep quantum question"}], "stream": True},
    )
    ev17 = sse_events(r17.text)
    kinds17 = [k for k, _ in ev17]
    check("T17 status 200", r17.status_code == 200, str(r17.status_code))
    check("T17 close present", "close" in kinds17, str(kinds17))
    try:
        i_open17 = kinds17.index("open")
        i_keep17 = kinds17.index("keepalive")
        i_close17 = kinds17.index("close")
        i_think17 = kinds17.index("token_reasoning")
    except ValueError:
        i_open17 = i_keep17 = i_close17 = i_think17 = -1
    check(
        "T17 close after keepalives, before the reasoning token",
        -1 not in (i_open17, i_keep17, i_close17, i_think17)
        and i_open17 < i_keep17 < i_close17 < i_think17,
        str(kinds17),
    )
    ttft17 = ev17[i_close17][1] if i_close17 >= 0 else None
    check(
        "T17 TTFT measured at the first real token (>= prefill delay)",
        isinstance(ttft17, float) and ttft17 >= 0.8,
        f"ttft={ttft17}",
    )

    # ---- T18: meta-questions about the classification itself. The words
    # "creative"/"reasoning" appear INSIDE the message; the sidecar must
    # judge the INTENT (what the user wants as output), not the keywords.
    # Real-world repro (prod, GLM 5.3 Flash): "comment sont classifiées les
    # questions générales journalières ? creative ou reasoning ?" was
    # mislabeled "creative" — the literal word "creative" in the message
    # biased the classifier.
    print("\n== T18: meta-question mentioning both labels -> reasoning (intent, not vocabulary) ==")
    meta_question = (
        "Question: Je sais que ça ne fait pas de différence dans mon cas, "
        "mais comment sont classifiées les questions générales journalières ? "
        "creative ou reasoning ?"
    )
    r18 = client.post(
        f"{BASE}/v1/chat/completions",
        json={"messages": [{"role": "user", "content": meta_question}], "stream": True},
    )
    check("T18 status 200", r18.status_code == 200, str(r18.status_code))
    r18_reasoning = "".join(sse_reasoning(r18.text))
    check(
        "T18 routing block announced",
        "===== CHOIX DU ROUTEUR =====" in r18_reasoning,
        r18_reasoning[:200],
    )
    check(
        "T18 meta-question classified by INTENT -> reasoning",
        "Tâche: reasoning" in r18_reasoning,
        r18_reasoning[:400],
    )
    check(
        "T18 meta-question effort low (quick lookup, not max)",
        "Effort: low" in r18_reasoning,
        r18_reasoning[:400],
    )

    # ---- T19/T20: decision-model sidecar (/v1/systemone) ----
    # The proxy routes through a llama.cpp decision model that scores the
    # task (choice with DESCRIBED criteria) and the effort (score over the
    # EFFORTS scale) in one forward pass, gated by a confidence threshold.
    # The meta-question (which merely CONTAINS the words "creative" and
    # "reasoning") must be classified by intent -> reasoning, not lexically.
    print("\n== T19: decision-model sidecar classifies the meta-question by intent ==")
    start("systemone-mock", "systemone_backend.py", {"PORT": str(SYS1_PORT)}, SYS1_PORT)
    start(
        "dm-backend",
        "mock_backend.py",
        {"PORT": str(DM_BACKEND_PORT), "MODEL_ID": "mock-model"},
        DM_BACKEND_PORT,
    )
    start(
        "proxy-3",
        os.path.join(ROOT, "proxy.py"),
        {
            "PROXY_PORT": str(DM_PROXY_PORT),
            "LLAMA_BACKEND": f"http://127.0.0.1:{DM_BACKEND_PORT}",
            "SIDECAR_SYSTEMONE_URL": f"http://127.0.0.1:{SYS1_PORT}/v1/systemone",
            "SIDECAR_MIN_CONFIDENCE": "0.5",
            "EFFORTS": "low medium xhigh",
            "DEFAULT_REASONING_EFFORT": "medium",
        },
        DM_PROXY_PORT,
    )
    client19 = httpx.Client(timeout=30)
    r19 = client19.post(
        f"http://127.0.0.1:{DM_PROXY_PORT}/v1/chat/completions",
        json={
            "messages": [
                {"role": "user", "content": "comment sont classifiées les questions générales journalières ? creative ou reasoning ?"}
            ],
            "stream": True,
        },
    )
    check("T19 status 200", r19.status_code == 200, str(r19.status_code))
    reasoning19 = "".join(sse_reasoning(r19.text))
    check(
        "T19 meta-question -> Tâche: reasoning, source decision model",
        "Tâche: reasoning" in reasoning19 and "decision model (llama.cpp)" in reasoning19,
        reasoning19[:200],
    )
    received19 = client19.get(f"http://127.0.0.1:{DM_BACKEND_PORT}/received").json()["bodies"]
    check(
        "T19 effort injected (score 1 -> medium)",
        (received19[-1].get("chat_template_kwargs") or {}).get("reasoning_effort") == "medium",
        json.dumps(received19[-1].get("chat_template_kwargs")),
    )
    sys1_call = client19.get(f"http://127.0.0.1:{SYS1_PORT}/calls").json()
    check("T19 decision model consulted once", sys1_call["count"] == 1, str(sys1_call["count"]))
    payload19 = json.dumps(sys1_call["last"]).lower()
    check(
        "T19 task is a choice with DESCRIBED criteria",
        "does the user want creative writing" in payload19
        and "correctness matters more than style" in payload19,
        payload19[:300],
    )
    check(
        "T19 effort is a score over the EFFORTS scale",
        "how much reasoning effort" in payload19 and "agentic runs" in payload19,
        payload19[:300],
    )

    # ---- T20: low-confidence decision model -> default-effort fallback ----
    print("\n== T20: decision model confidence below threshold -> fallback ==")
    start(
        "systemone-lowconf",
        "systemone_backend.py",
        {"PORT": str(SYS1LC_PORT), "SYS1_CONFIDENCE": "0.2"},
        SYS1LC_PORT,
    )
    start(
        "lc-backend",
        "mock_backend.py",
        {"PORT": str(LC_BACKEND_PORT), "MODEL_ID": "mock-model"},
        LC_BACKEND_PORT,
    )
    start(
        "proxy-4",
        os.path.join(ROOT, "proxy.py"),
        {
            "PROXY_PORT": str(LC_PROXY_PORT),
            "LLAMA_BACKEND": f"http://127.0.0.1:{LC_BACKEND_PORT}",
            "SIDECAR_SYSTEMONE_URL": f"http://127.0.0.1:{SYS1LC_PORT}/v1/systemone",
            "SIDECAR_MIN_CONFIDENCE": "0.5",
            "EFFORTS": "low medium xhigh",
            "DEFAULT_REASONING_EFFORT": "medium",
        },
        LC_PROXY_PORT,
    )
    client20 = httpx.Client(timeout=30)
    r20 = client20.post(
        f"http://127.0.0.1:{LC_PROXY_PORT}/v1/chat/completions",
        json={
            "messages": [
                {"role": "user", "content": "comment sont classifiées les questions générales journalières ? creative ou reasoning ?"}
            ],
            "stream": True,
        },
    )
    check("T20 status 200", r20.status_code == 200, str(r20.status_code))
    reasoning20 = "".join(sse_reasoning(r20.text))
    check(
        "T20 block announces the default effort",
        "EFFORT par défaut" in reasoning20,
        reasoning20[:200],
    )
    received20 = client20.get(f"http://127.0.0.1:{LC_BACKEND_PORT}/received").json()["bodies"]
    check(
        "T20 fallback effort applied (medium)",
        (received20[-1].get("chat_template_kwargs") or {}).get("reasoning_effort") == "medium",
        json.dumps(received20[-1].get("chat_template_kwargs")),
    )

    # ---- T9: sidecar dead -> fallback DEFAULT_REASONING_EFFORT=medium ----
    print("\n== T9: sidecar dead -> fallback effort ==")
    sidecar_proc = procs[0]  # started first
    sidecar_proc.send_signal(signal.SIGTERM)
    sidecar_proc.wait(timeout=5)
    r = client.post(
        f"{BASE}/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "a complex multi-step planning question"}], "stream": False},
    )
    check("T9 status 200 (proxy still works)", r.status_code == 200, str(r.status_code))
    received = client.get(f"http://127.0.0.1:{BACKEND_PORT}/received").json()["bodies"]
    check(
        "T9 fallback effort applied",
        received[-1].get("chat_template_kwargs", {}).get("reasoning_effort") == "medium",
        json.dumps(received[-1].get("chat_template_kwargs")),
    )

    # ---- T10: proxy health ----
    print("\n== T10: /proxy-health ==")
    r = client.get(f"{BASE}/proxy-health")
    check("T10 health ok", r.json().get("status") == "ok")
    check("T10 health reports creative backend", (r.json().get("creative_backend") or "").endswith(str(CREATIVE_PORT)), r.json().get("creative_backend"))

    kill_all()
    print("\n== RESULT ==")
    if failures:
        print(f"{len(failures)} FAILURE(S):")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
