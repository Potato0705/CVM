#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Certified Generative Agentic Assessment -- generative boundary-anchor proposer.

CAPABILITY FACE of the thesis: an agent that *generates* calibrated sample essays
for under-covered / boundary score levels that a retrieval system structurally
cannot supply. Retrieval can only pick essays that already exist in the train
pool; sparse or empty score levels (e.g. the P7 high tail, where the certificate
flags ``high_tail_under_scoring``) have no real essays to pick. The agent writes
new exemplars to fill exactly those gaps.

SAFETY FACE: generated anchors carry NO privileged trust. They are injected into
candidate anchor banks and must survive the SAME deterministic certificate +
held-out audit that governs every other proposal. A generated bank ships only if
it actually improves held-out scoring; the agent cannot self-certify (this is the
"LLM proposes, certificate disposes" asymmetry, extended from selection to
generation).

The module emits proposals in the ``icar_llm_proposer`` / ``repair_proposals``
schema so they flow through ``run_icar_pilot`` scoring -> certificate -> audit
unchanged. It ALSO returns the synthetic train rows so the caller can register
them in the train pool used to materialize anchors (each anchor's ``essay_text``
travels inside the row, so no fixed-corpus lookup is needed).
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

from scripts.analysis.validate_icar_design import (  # noqa: E402
    PROMPT_SCORE_RANGES,
    parse_jsonish_list,
    rows_by_id,
    score_quality,
    token_len,
)
from scripts.analysis.icar_llm_proposer import (  # noqa: E402
    _gen,
    _patch_bank,
    _snippet,
)

# Synthetic anchors get ids in a dedicated namespace so they never collide with
# real ASAP essay_ids and are trivially identifiable downstream.
SYN_ID_BASE = 900000


# --------------------------------------------------------------------------- #
# Deterministic coverage diagnosis
# --------------------------------------------------------------------------- #
def coverage_by_score(train: Sequence[Dict[str, Any]], score_min: int, score_max: int) -> Dict[int, int]:
    counts = {s: 0 for s in range(score_min, score_max + 1)}
    for r in train:
        s = int(r["domain1_score"])
        if s in counts:
            counts[s] += 1
    return counts


def target_levels(
    train: Sequence[Dict[str, Any]],
    prompt: int,
    *,
    min_count: int = 2,
    max_targets: int = 5,
    high_only: bool = True,
) -> Tuple[List[int], Dict[int, int], int]:
    """Under-covered score levels, high tail first (where retrieval is weakest)."""
    score_min, score_max = PROMPT_SCORE_RANGES[prompt]
    span = max(1, score_max - score_min)
    high_min = math.ceil(score_min + 2.0 * span / 3.0)
    counts = coverage_by_score(train, score_min, score_max)
    cands: List[Tuple[int, int, int]] = []
    for s in range(score_min, score_max + 1):
        if high_only and s < high_min:
            continue
        c = counts[s]
        if c < min_count:
            cands.append((c, -s, s))  # fewest first, then highest score first
    cands.sort()
    targets = [s for _, _, s in cands][:max_targets]
    if not targets:
        # No coverage gap in the high band (high essays are plentiful but the
        # certificate still flags high_tail_under_scoring): target the top score
        # levels for PROTOTYPICALITY -- generate maximally clear high exemplars
        # that real (often borderline) essays cannot match. The agent's edge here
        # is exemplar clarity, not coverage.
        targets = [s for s in range(score_max, score_max - max_targets, -1) if s >= high_min][:max_targets]
        if not targets:
            targets = [score_max]
    return targets, counts, high_min


def _by_score(rows: Sequence[Dict[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
    out: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        out[int(r["domain1_score"])].append(r)
    return out


def median_words_for(
    by_score: Dict[int, List[Dict[str, Any]]],
    target: int,
    score_min: int,
    score_max: int,
    fallback: int = 250,
) -> int:
    """Typical length of essays at (or nearest to) the target level."""
    for delta in range((score_max - score_min) + 1):
        for s in (target - delta, target + delta):
            rows = by_score.get(s, [])
            if rows:
                lens = sorted(token_len(r["essay_text"]) for r in rows)
                return int(lens[len(lens) // 2])
    return fallback


def nearest_exemplars(
    by_score: Dict[int, List[Dict[str, Any]]],
    target: int,
    score_min: int,
    score_max: int,
    n: int = 2,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for delta in range((score_max - score_min) + 1):
        for s in (target - delta, target + delta):
            if score_min <= s <= score_max:
                for r in by_score.get(s, []):
                    out.append(r)
                    if len(out) >= n:
                        return out
    return out[:n]


# --------------------------------------------------------------------------- #
# Generation (LLM)
# --------------------------------------------------------------------------- #
_PREAMBLE_RE = re.compile(
    r"^\s*(here(?:'s| is)\b[^\n:]{0,120}:|sure[,!.][^\n:]{0,80}:|essay\s*:|response\s*:|"
    r"certainly[,!.][^\n:]{0,80}:|below is\b[^\n:]{0,120}:)\s*",
    re.IGNORECASE,
)


def _clean_essay(text: str) -> str:
    t = (text or "").strip()
    t = re.sub(r"^```[a-zA-Z]*\s*", "", t).strip()
    t = re.sub(r"\s*```$", "", t).strip()
    m = _PREAMBLE_RE.match(t)
    if m and 0 < m.end() <= 160 and m.end() < len(t):
        t = t[m.end():].strip()
    if len(t) >= 2 and t[0] in "\"'“" and t[-1] in "\"'”":
        t = t[1:-1].strip()
    return t


def generate_anchor_essay(
    backend: Any,
    *,
    prompt: int,
    target_score: int,
    instruction: str,
    exemplars: Sequence[Dict[str, Any]],
    target_words: int,
    max_new_tokens: int,
) -> Tuple[str, str]:
    score_min, score_max = PROMPT_SCORE_RANGES[prompt]
    ex_lines = []
    for r in exemplars:
        ex_lines.append(
            f"[REAL student essay scored {int(r['domain1_score'])}/{score_max}, "
            f"~{token_len(r['essay_text'])} words]\n{_snippet(r['essay_text'], 220)}"
        )
    ex_text = "\n\n".join(ex_lines) if ex_lines else "(no close real exemplars available)"
    user = (
        "You are an expert writer producing CALIBRATION essays for an automated "
        f"essay-scoring system on ASAP prompt {prompt}. A trained rater scores essays "
        f"on an integer {score_min}-{score_max} scale.\n\n"
        "RATER INSTRUCTION / RUBRIC (what the score means):\n"
        f"{(instruction or '').strip()[:1800]}\n\n"
        "REAL student essays near the target score (calibrate style, length, and "
        "sophistication to these):\n"
        f"{ex_text}\n\n"
        f"TASK: Write ONE new, original student essay that a trained rater following the "
        f"rubric above would score EXACTLY {target_score} out of {score_max}.\n"
        "Requirements:\n"
        f"- A complete, authentic student response of about {target_words} words.\n"
        f"- Its quality must clearly merit {target_score}/{score_max} -- not higher, not lower.\n"
        "- Write only the student's prose. Do NOT mention the score, the rubric, or that "
        "this is a sample, and do NOT add any title, preamble, or commentary.\n\n"
        "Output ONLY the essay text:"
    )
    raw = _gen(backend, user, max_new_tokens)
    return _clean_essay(raw), raw or ""


def build_synthetic_rows(
    backend: Any,
    *,
    train: Sequence[Dict[str, Any]],
    prompt: int,
    instruction: str,
    targets: Sequence[int],
    per_target: int,
    template_row: Dict[str, Any],
    min_words: int = 60,
    verbose: bool = False,
) -> List[Dict[str, Any]]:
    score_min, score_max = PROMPT_SCORE_RANGES[prompt]
    by_score = _by_score(train)
    syn_rows: List[Dict[str, Any]] = []
    next_id = SYN_ID_BASE
    for s in targets:
        tw = median_words_for(by_score, s, score_min, score_max)
        max_new = min(1024, max(384, int(tw * 1.6)))
        exemplars = nearest_exemplars(by_score, s, score_min, score_max, n=2)
        for _ in range(per_target):
            text, raw = generate_anchor_essay(
                backend,
                prompt=prompt,
                target_score=s,
                instruction=instruction,
                exemplars=exemplars,
                target_words=tw,
                max_new_tokens=max_new,
            )
            wc = token_len(text)
            ok = wc >= min_words
            row = dict(template_row)
            row["essay_id"] = next_id
            row["domain1_score"] = int(s)
            row["essay_text"] = text
            row["__synthetic__"] = True
            row["__target_score__"] = int(s)
            row["__words__"] = int(wc)
            row["__gen_ok__"] = bool(ok)
            row["__raw_preview__"] = (raw or "")[:200]
            syn_rows.append(row)
            if verbose:
                print(f"[gen] target={s} id={next_id} words={wc} ok={ok}", flush=True)
            next_id += 1
    return syn_rows


# --------------------------------------------------------------------------- #
# Top-level: produce proposals (repair_proposals schema) + synthetic rows
# --------------------------------------------------------------------------- #
def generative_repair_proposals(
    *,
    backend: Any,
    train: Sequence[Dict[str, Any]],
    parent_row: Dict[str, Any],
    prompt: int,
    instruction: str,
    k: int = 19,
    existing_ids: Optional[set] = None,
    min_count: int = 2,
    max_targets: int = 5,
    per_target: int = 2,
    doses: Sequence[int] = (2, 4, 6),
    verbose: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Generate boundary anchors, build hybrid (retrieval + generated) k-banks.

    Returns ``(proposals, synthetic_rows_to_register, meta)``. ``proposals`` use
    the same schema as ``llm_repair_proposals`` (failure="generative_repair").
    ``synthetic_rows_to_register`` must be appended to the train pool (and their
    ids to ``train_ids``) before scoring so anchor materialization can find them.
    """
    score_min, score_max = PROMPT_SCORE_RANGES[prompt]
    existing_ids = set(int(x) for x in (existing_ids or set()))

    targets, counts, high_min = target_levels(
        train, prompt, min_count=min_count, max_targets=max_targets, high_only=True
    )
    if verbose:
        covered = {s: c for s, c in counts.items() if c > 0}
        print(f"[gen-proposer] P{prompt} coverage(non-zero)={covered}", flush=True)
        print(
            f"[gen-proposer] under-covered high-tail targets={targets} "
            f"(high_min={high_min}, min_count={min_count})",
            flush=True,
        )

    template_row = dict(train[0])
    all_syn = build_synthetic_rows(
        backend,
        train=train,
        prompt=prompt,
        instruction=instruction,
        targets=targets,
        per_target=per_target,
        template_row=template_row,
        verbose=verbose,
    )
    good_syn = [r for r in all_syn if r.get("__gen_ok__")]
    if verbose:
        print(
            f"[gen-proposer] generated {len(all_syn)} essays, {len(good_syn)} usable "
            f"(>= min_words)",
            flush=True,
        )

    # Augmented pools (real + GOOD synthetic only) for bank patching/materialization.
    aug_train = [*train, *good_syn]
    train_by_id = rows_by_id(aug_train)
    by_score = _by_score(aug_train)

    parent_ids = [int(x) for x in parse_jsonish_list(parent_row.get("anchor_ids"))]
    syn_sorted = sorted(good_syn, key=lambda r: (-int(r["domain1_score"]), int(r["essay_id"])))
    syn_ids = [int(r["essay_id"]) for r in syn_sorted]

    proposals: List[Dict[str, Any]] = []
    seen_sigs: set = set()
    specs: List[Tuple[str, int]] = [(f"gen{d}", int(d)) for d in doses]
    specs.append(("gen_all", len(syn_ids)))
    for name, dose in specs:
        dose = min(dose, len(syn_ids))
        if dose <= 0:
            continue
        front = syn_ids[:dose]
        front_set = set(front)
        llm_ids = front + [i for i in parent_ids if i not in front_set]
        patched, info = _patch_bank(
            llm_ids, train_by_id, by_score, existing_ids, prompt, k, target_bands=targets
        )
        if len(patched) != k:
            continue
        sig = tuple(sorted(int(x["essay_id"]) for x in patched))
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        n_syn_in = sum(1 for r in patched if int(r["essay_id"]) >= SYN_ID_BASE)
        if n_syn_in == 0:
            # No generated anchor survived the patch -> identical to retrieval, skip.
            continue
        quality = score_quality(patched, score_min, score_max)
        proposals.append(
            {
                "failure": "generative_repair",
                "proposal_idx": len(proposals),
                "anchor_ids": [int(x["essay_id"]) for x in patched],
                "anchor_scores": quality["scores"],
                "quality": quality,
                "llm_rationale": (
                    f"{name}: inject {n_syn_in} generated boundary anchors at levels "
                    f"{targets} over the retrieval-k{len(parent_ids)} base bank"
                ),
                "gen_patch": {
                    "variant": name,
                    "dose": dose,
                    "n_syn_in_bank": int(n_syn_in),
                    "targets": list(targets),
                    "patch_kept": info.get("llm_kept"),
                },
            }
        )
        if verbose:
            ids = [int(x["essay_id"]) for x in patched]
            print(
                f"[gen-proposer] {name}: n_syn_in_bank={n_syn_in} k={len(ids)} ids={ids}",
                flush=True,
            )

    meta = {
        "targets": list(targets),
        "coverage": counts,
        "high_min": high_min,
        "n_synth_generated": len(all_syn),
        "n_synth_usable": len(good_syn),
        "n_proposals": len(proposals),
        "all_synthetic_rows": all_syn,
        "parent_k": len(parent_ids),
    }
    return proposals, good_syn, meta
