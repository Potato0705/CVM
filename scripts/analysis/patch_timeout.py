#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Make call_llm's hard/soft request timeout env-configurable (CALL_LLM_HARD / CALL_LLM_SOFT),
default 25/20. Needed so slow reasoning/frontier graders get a longer budget instead of
timing out into FALLBACK-median. Idempotent + guarded by asserts."""
import io

F = "wise_aes.py"
s = io.open(F, encoding="utf-8").read()

DEF_OLD = "def _post_hard_timeout(url, headers, payload, soft=20, hard=25):"
DEF_NEW = ("def _post_hard_timeout(url, headers, payload, "
           "soft=int(os.environ.get('CALL_LLM_SOFT', '20')), "
           "hard=int(os.environ.get('CALL_LLM_HARD', '25'))):")
CALL_OLD = "_post_hard_timeout(url, headers, payload, soft=20, hard=25)"
CALL_NEW = "_post_hard_timeout(url, headers, payload)"

if DEF_NEW in s:
    print("ALREADY_PATCHED")
else:
    assert DEF_OLD in s, "def signature not found (already changed?)"
    assert CALL_OLD in s, "call site not found"
    assert "import os" in s, "os not imported in wise_aes.py"
    s = s.replace(DEF_OLD, DEF_NEW).replace(CALL_OLD, CALL_NEW)
    io.open(F, "w", encoding="utf-8").write(s)
    print("TIMEOUT_PATCHED: now reads CALL_LLM_SOFT / CALL_LLM_HARD (defaults 20/25)")
