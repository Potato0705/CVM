#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Probe whether OpenRouter (reachable from this server) can route to FRONTIER graders
(GPT-4-class / Claude / Gemini), which direct OpenAI/Anthropic APIs region-block.
OPENROUTER_API_KEY injected at launch (env), never stored.
"""
import os, sys, time, json, requests

key = os.environ.get("OPENROUTER_API_KEY")
if not key:
    print("NO OPENROUTER_API_KEY in env"); sys.exit(1)

MODELS = [
    # xAI Grok (frontier, different vendor — may not be region-blocked)
    "x-ai/grok-4", "x-ai/grok-3", "x-ai/grok-3-mini", "x-ai/grok-2-1212", "x-ai/grok-beta",
    # strongest accessible open / capability-ceiling
    "meta-llama/llama-3.1-405b-instruct",
    "qwen/qwen3-235b-a22b", "qwen/qwen3-235b-a22b-thinking-2507", "qwen/qwen-max",
    "mistralai/mistral-large-2411",
    "nvidia/llama-3.3-nemotron-super-49b-v1.5", "nvidia/llama-3.1-nemotron-70b-instruct",
    # other-vendor frontier-adjacent
    "amazon/nova-pro-v1", "cohere/command-a", "deepseek/deepseek-chat-v3-0324",
]

URL = "https://openrouter.ai/api/v1/chat/completions"
ok_models = []
for m in MODELS:
    try:
        t0 = time.time()
        r = requests.post(URL,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={"model": m,
                  "messages": [{"role": "user", "content": "Reply with only the integer 7, nothing else."}],
                  "max_tokens": 30},
            timeout=60)
        dt = time.time() - t0
        if r.status_code == 200:
            j = r.json()
            c = (j.get("choices", [{}])[0].get("message", {}) or {}).get("content", "")
            prov = j.get("provider", "")
            print(f"OK    {m:32s} 200 {dt:4.1f}s prov={prov!s:14.14} -> {c!r}")
            ok_models.append(m)
        else:
            # surface the real reason (region block, no-access, no-credits, bad-id)
            print(f"FAIL  {m:32s} {r.status_code} {r.text[:160]!r}")
    except Exception as e:
        print(f"EXC   {m:32s} {type(e).__name__}: {str(e)[:110]}")

print("\n=== USABLE FRONTIER MODELS ===")
print(ok_models if ok_models else "(none)")
