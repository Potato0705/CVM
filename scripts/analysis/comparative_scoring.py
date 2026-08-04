#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Comparative / ordinal anchored scoring protocol -- the "how to score" lever.

The current protocol is POINTWISE: "given k anchors, score this essay smin-smax".
Its failure modes on hard prompts are scale_compression and high_tail_under_scoring
(predictions squashed toward the middle; strong essays under-scored). These are
calibration failures of absolute pointwise judgment.

This module reframes scoring as COMPARATIVE / ORDINAL PLACEMENT: the anchor bank
is presented as a calibration ladder sorted low->high, and the LLM places the
target essay by explicit comparison ("at least as good as the score-X reference?
clearly worse than score-Y?"). Pairwise/ordinal judgments are more reliable than
pointwise for LLM judges, and the framing directly fights mid-compression. It also
connects to the project's Ordinal Anchor Graph (placement on an ordinal ladder).

Single LLM call per essay (same cost as pointwise). Returns rows in the same
schema as run_anchor_budget_experiment.score_items so downstream metrics reuse.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from scripts.analysis.icar_llm_proposer import _gen, _extract_json


def _anchor_score(a: Any) -> int:
    if isinstance(a, dict):
        return int(a.get("gold_score", a.get("domain1_score")))
    return int(getattr(a, "gold_score"))


def _anchor_text(a: Any) -> str:
    if isinstance(a, dict):
        return str(a.get("essay_text", ""))
    return str(getattr(a, "essay_text", ""))


def ladder_text(anchors: Sequence[Any], max_words: int = 320) -> Tuple[str, List[Any]]:
    srt = sorted(anchors, key=_anchor_score)
    lines: List[str] = []
    for i, a in enumerate(srt):
        words = _anchor_text(a).split()
        snip = " ".join(words[:max_words]) + (" ..." if len(words) > max_words else "")
        lines.append(f"[Reference {i + 1} | Known Score {_anchor_score(a)}]\n{snip}")
    return "\n\n".join(lines), srt


def parse_final_score(text: str, score_min: int, score_max: int) -> int:
    obj = _extract_json(text)
    val: Optional[int] = None
    if isinstance(obj, dict) and "final_score" in obj:
        try:
            val = int(round(float(obj["final_score"])))
        except Exception:
            val = None
    if val is None:
        m = re.findall(r'"?final[_ ]?score"?\s*[:=]\s*(-?\d+)', text or "", re.IGNORECASE)
        if m:
            val = int(m[-1])
    if val is None:
        m = re.findall(r"-?\d+", text or "")
        if m:
            val = int(m[-1])
    if val is None:
        val = (score_min + score_max) // 2
    return max(score_min, min(score_max, val))


def build_comparative_prompt(
    instruction: str,
    ladder: str,
    essay_text: str,
    score_min: int,
    score_max: int,
    essay_words: int = 450,
) -> str:
    ess = " ".join(str(essay_text).split()[:essay_words])
    return (
        f"{instruction.strip()}\n\n"
        f"Valid scores: integers from {score_min} to {score_max}.\n\n"
        "CALIBRATION LADDER -- reference essays with known scores, ordered lowest to highest:\n"
        f"{ladder}\n\n"
        "TARGET ESSAY to score:\n"
        f"{ess}\n\n"
        "Score the TARGET by COMPARISON to the ladder, not by absolute impression:\n"
        "1. Going from the highest reference down, find the highest-scoring reference the "
        "target is AT LEAST AS GOOD AS.\n"
        "2. Find the lowest-scoring reference the target is clearly WORSE THAN.\n"
        "3. Place the target between those two; if its quality matches a reference, take that "
        "reference's score.\n"
        "Do NOT compress toward the middle: if the target is as strong as a high reference it "
        "MUST score high; if as weak as a low reference it MUST score low.\n"
        "First name the references it beats and loses to in one short line, then end with ONLY "
        'the JSON: {"final_score": <integer>}'
    )


def pick_pivots(anchors: Sequence[Any], n_pivots: int) -> List[Any]:
    """Evenly-spread anchors across the score ladder (by gold score)."""
    import numpy as np

    srt = sorted(anchors, key=_anchor_score)
    if len(srt) <= n_pivots:
        return srt
    idx = sorted(set(np.linspace(0, len(srt) - 1, n_pivots).round().astype(int).tolist()))
    return [srt[i] for i in idx]


def build_ab_prompt(instruction, essay_first, essay_second, words=320):
    a = " ".join(str(essay_first).split()[:words])
    b = " ".join(str(essay_second).split()[:words])
    return (
        f"{instruction.strip()}\n\n"
        "Below are two essays written for the SAME task. Judge overall quality per the rubric "
        "(content, organization, language); do not reward mere length.\n\n"
        f"ESSAY A:\n{a}\n\nESSAY B:\n{b}\n\n"
        "Which essay is higher quality? Answer with ONE token: A, B, or TIE."
    )


def parse_ab(text: str) -> str:
    for tok in re.findall(r"[A-Za-z]+", (text or "")):
        u = tok.upper()
        if u == "A":
            return "A"
        if u == "B":
            return "B"
        if u.startswith("TIE") or u.startswith("SAME") or u == "EQUAL":
            return "TIE"
    return "TIE"


def score_items_pairwise(
    backend: Any,
    items: Sequence[Dict[str, Any]],
    instruction: str,
    anchors: Sequence[Any],
    score_min: int,
    score_max: int,
    *,
    n_pivots: int = 7,
    anchor_words: int = 320,
    essay_words: int = 450,
    max_new_tokens: int = 8,
    verbose: bool = False,
) -> List[Dict[str, Any]]:
    """TRUE binary pairwise, ORDER-BALANCED to cancel position bias: each pivot is
    compared in BOTH orders (target-as-A and target-as-B); the two verdicts are
    summed. Target is placed at the crossover between the highest pivot it is >= to
    and the lowest it is < than."""
    pivots = pick_pivots(anchors, n_pivots)
    pivot_scores = [_anchor_score(p) for p in pivots]
    rows: List[Dict[str, Any]] = []
    for n, item in enumerate(items):
        verdicts = []
        for p in pivots:
            tgt, ref = item["essay_text"], _anchor_text(p)
            r1 = parse_ab(_gen(backend, build_ab_prompt(instruction, tgt, ref, anchor_words), max_new_tokens))
            v1 = 1 if r1 == "A" else (-1 if r1 == "B" else 0)   # +1 => target better
            r2 = parse_ab(_gen(backend, build_ab_prompt(instruction, ref, tgt, anchor_words), max_new_tokens))
            v2 = 1 if r2 == "B" else (-1 if r2 == "A" else 0)   # +1 => target better
            verdicts.append(v1 + v2)   # [-2,2]; >0 target better, <0 worse, 0 tie/ambiguous
        beaten = [s for s, v in zip(pivot_scores, verdicts) if v >= 0]
        lost = [s for s, v in zip(pivot_scores, verdicts) if v < 0]
        if beaten and lost:
            pred = (max(beaten) + min(lost)) / 2.0
        elif beaten:
            pred = float(max(pivot_scores))
        elif lost:
            pred = float(min(pivot_scores))
        else:
            pred = (score_min + score_max) / 2.0
        pred = int(round(max(score_min, min(score_max, pred))))
        rows.append(
            {
                "essay_id": int(item["essay_id"]),
                "gold_score": int(item["domain1_score"]),
                "pred_score": int(pred),
                "raw_text": "verdicts=%s pivots=%s" % (verdicts, pivot_scores),
            }
        )
        if verbose and (n + 1) % 25 == 0:
            print(f"[pairwise] scored {n + 1}/{len(items)} ({2 * n_pivots} cmps each)", flush=True)
    return rows


def score_items_hybrid_rescue(
    backend: Any,
    items: Sequence[Dict[str, Any]],
    instruction: str,
    anchors: Sequence[Any],
    base_preds: Dict[int, int],
    score_min: int,
    score_max: int,
    *,
    n_pivots: int = 7,
    bump_min_v: int = 2,
    trigger_min: Optional[int] = None,
    anchor_words: int = 320,
    max_new_tokens: int = 8,
    verbose: bool = False,
) -> List[Dict[str, Any]]:
    """HYBRID: pointwise base score + conservative high-tail rescue.

    Pointwise is well-calibrated on low/mid but never reaches the top (max_recall=0).
    For essays whose pointwise pred >= trigger_min, compare (ORDER-BALANCED) the
    target against pivot anchors scored ABOVE its current pred; bump the pred UP to
    the highest such pivot it beats with strong agreement (v >= bump_min_v, i.e. both
    orders call the target better when bump_min_v=2). Only ever bumps UP, so it keeps
    pointwise calibration everywhere except where pointwise demonstrably under-scores
    the high tail.
    """
    import math

    if trigger_min is None:
        span = max(1, score_max - score_min)
        trigger_min = math.floor(score_min + span / 3.0)  # low_max
    pivots = pick_pivots(anchors, n_pivots)
    pivot_scores = [_anchor_score(p) for p in pivots]
    rows: List[Dict[str, Any]] = []
    n_bumped = 0
    for n, item in enumerate(items):
        eid = int(item["essay_id"])
        base = int(base_preds.get(eid, (score_min + score_max) // 2))
        final = base
        if base >= trigger_min:
            for p, ps in zip(pivots, pivot_scores):
                if ps <= final:  # only pivots strictly above the current (possibly bumped) level
                    continue
                tgt, ref = item["essay_text"], _anchor_text(p)
                r1 = parse_ab(_gen(backend, build_ab_prompt(instruction, tgt, ref, anchor_words), max_new_tokens))
                v1 = 1 if r1 == "A" else (-1 if r1 == "B" else 0)
                r2 = parse_ab(_gen(backend, build_ab_prompt(instruction, ref, tgt, anchor_words), max_new_tokens))
                v2 = 1 if r2 == "B" else (-1 if r2 == "A" else 0)
                if (v1 + v2) >= bump_min_v:
                    final = ps  # climb the ladder
        if final != base:
            n_bumped += 1
        rows.append(
            {
                "essay_id": eid,
                "gold_score": int(item["domain1_score"]),
                "pred_score": int(max(score_min, min(score_max, final))),
                "raw_text": "base=%d final=%d" % (base, final),
            }
        )
        if verbose and (n + 1) % 50 == 0:
            print(f"[hybrid] scored {n + 1}/{len(items)} bumped={n_bumped}", flush=True)
    if verbose:
        print(f"[hybrid] total bumped {n_bumped}/{len(items)} (trigger>={trigger_min}, bump_v>={bump_min_v})", flush=True)
    return rows


def score_items_comparative(
    backend: Any,
    items: Sequence[Dict[str, Any]],
    instruction: str,
    anchors: Sequence[Any],
    score_min: int,
    score_max: int,
    *,
    max_new_tokens: int = 200,
    anchor_words: int = 320,
    essay_words: int = 450,
    verbose: bool = False,
) -> List[Dict[str, Any]]:
    ladder, _srt = ladder_text(anchors, max_words=anchor_words)
    rows: List[Dict[str, Any]] = []
    for n, item in enumerate(items):
        prompt = build_comparative_prompt(
            instruction, ladder, item["essay_text"], score_min, score_max, essay_words=essay_words
        )
        raw = _gen(backend, prompt, max_new_tokens)
        pred = parse_final_score(raw, score_min, score_max)
        rows.append(
            {
                "essay_id": int(item["essay_id"]),
                "gold_score": int(item["domain1_score"]),
                "pred_score": int(pred),
                "raw_text": raw,
            }
        )
        if verbose and (n + 1) % 50 == 0:
            print(f"[comparative] scored {n + 1}/{len(items)}", flush=True)
    return rows
