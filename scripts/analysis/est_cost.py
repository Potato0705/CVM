#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Estimate per-grader CVM-sweep cost from OpenRouter pricing (public endpoint, no key)."""
import requests

WANT = ["x-ai/grok-4.3", "amazon/nova-pro-v1", "qwen/qwen3-235b-a22b-thinking-2507",
        "qwen/qwen3-235b-a22b", "cohere/command-a", "deepseek/deepseek-r1"]
# per grader: 8 prompts x 60 essays x ~13 edits ~= 6240 calls; ~1500 in + ~400 out (more for reasoning)
IN, OUT = 9.4e6, 2.5e6

d = requests.get("https://openrouter.ai/api/v1/models", timeout=30).json()["data"]
by = {m["id"]: m for m in d}
print("per-grader sweep ~= 6240 calls (8 prompts x 60 essays x ~13 edits)")
print(f"assuming ~{IN/1e6:.1f}M input + ~{OUT/1e6:.1f}M output tokens total\n")
for mid in WANT:
    m = by.get(mid)
    if not m:
        print(f"{mid:40s}  (not found)"); continue
    p = m["pricing"]
    pi, po = float(p["prompt"]), float(p["completion"])
    est = pi * IN + po * OUT
    print(f"{mid:40s} in=${pi*1e6:6.2f}/M  out=${po*1e6:7.2f}/M  ~= ${est:6.1f}/grader")
