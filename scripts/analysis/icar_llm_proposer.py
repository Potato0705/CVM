#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Rung-3 LLM-driven ICAR proposer: Failure Diagnoser + Anchor Repair Planner.

Two LLM agents *propose* same-budget (k) anchor-bank repairs; the deterministic
APRC risk certificate + audit sentinel still *dispose* (select / verify). This
preserves the "LLM proposes, certificate disposes" asymmetry that separates this
work from LLM-self-evaluation agentic systems.

Output schema is identical to
``scripts.analysis.validate_icar_design.repair_proposals`` so the proposals flow
through the existing ``run_icar_pilot`` scoring -> certificate -> audit pipeline
unchanged. Each proposal is a dict:

    {
      "failure": "llm_repair",
      "proposal_idx": int,
      "anchor_ids": [k essay_ids],
      "anchor_scores": [k gold scores],
      "quality": <score_quality dict>,
      "llm_rationale": str,
      "llm_patch": {"llm_kept": int, "injected": int, "n_llm_ids": int},
    }

The Anchor Repair Planner only *chooses* ids; all hard structural constraints
(k, distinct, train-only, score range, >=0.75 span, both extremes, low/mid/high
band support, >=20% novelty) are guaranteed by a minimal deterministic patch so
that every emitted proposal passes ``validate_proposal``. The patch is minimal:
the LLM's choices fill the bank first and are only overridden to satisfy a
violated constraint, and ``llm_patch`` records how many anchors were LLM-kept.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from scripts.analysis.validate_icar_design import (
    PROMPT_SCORE_RANGES,
    failure_profile,
    parse_jsonish_list,
    rows_by_id,
    safe_float,
    score_quality,
    token_len,
)


# --------------------------------------------------------------------------- #
# Low-level helpers
# --------------------------------------------------------------------------- #
def _gen(backend: Any, user_text: str, max_new_tokens: int) -> str:
    """Greedy free-form generation through the LocalLlamaBackend chat path."""
    chat = backend._apply_chat_template(user_text)
    text, _ = backend._generate(chat, max_new_tokens=max_new_tokens, return_hidden=False)
    return text or ""


def _is_int(x: Any) -> bool:
    try:
        int(x)
        return True
    except Exception:
        return False


def _snippet(text: str, max_words: int = 110) -> str:
    words = (text or "").split()
    if len(words) <= max_words:
        return " ".join(words)
    head = " ".join(words[: max_words - 30])
    tail = " ".join(words[-30:])
    return head + " ... " + tail


def _extract_json(text: str) -> Optional[Any]:
    """Best-effort JSON extraction from a possibly-noisy LLM response."""
    if not text:
        return None
    candidates: List[str] = []
    fence = re.search(r"```(?:json)?\s*(.+?)```", text, re.DOTALL)
    if fence:
        candidates.append(fence.group(1))
    candidates.append(text)
    arr = re.search(r"\[.*\]", text, re.DOTALL)
    if arr:
        candidates.append(arr.group(0))
    obj = re.search(r"\{.*\}", text, re.DOTALL)
    if obj:
        candidates.append(obj.group(0))
    for c in candidates:
        try:
            return json.loads(c)
        except Exception:
            continue
    return None


def _band(s: int, score_min: int, score_max: int) -> int:
    span = max(1, score_max - score_min)
    low_max = math.floor(score_min + span / 3.0)
    high_min = math.ceil(score_min + 2.0 * span / 3.0)
    if s <= low_max:
        return 0
    if s >= high_min:
        return 2
    return 1


def _ladder_scores(populated: Sequence[int], k: int) -> List[int]:
    if not populated:
        return []
    idx = np.linspace(0, len(populated) - 1, min(k, len(populated))).round().astype(int)
    out: List[int] = []
    for i in idx:
        v = int(populated[int(i)])
        if v not in out:
            out.append(v)
    return out


# --------------------------------------------------------------------------- #
# Agent A: Failure Diagnoser (LLM)
# --------------------------------------------------------------------------- #
def diagnose(
    backend: Any,
    parent_row: Dict[str, Any],
    parent_bank: Sequence[Dict[str, Any]],
    prompt: int,
    failures: Sequence[str],
    max_new_tokens: int = 360,
) -> Dict[str, Any]:
    score_min, score_max = PROMPT_SCORE_RANGES[prompt]
    scores = sorted(int(x["domain1_score"]) for x in parent_bank)
    metrics = {
        "val_sel_qwk": round(safe_float(parent_row.get("val_sel_qwk")), 4),
        "val_sel_high_recall": round(safe_float(parent_row.get("val_sel_high_recall")), 4),
        "val_sel_max_recall": round(safe_float(parent_row.get("val_sel_max_recall")), 4),
        "val_sel_sci": round(safe_float(parent_row.get("val_sel_sci")), 4),
        "val_sel_range_coverage": round(safe_float(parent_row.get("val_sel_range_coverage")), 4),
        "diag_sel_qwk_gap": round(safe_float(parent_row.get("diag_sel_qwk_gap")), 4),
        "bootstrap_qwk_std": round(safe_float(parent_row.get("bootstrap_qwk_std")), 4),
    }
    user = (
        "You are the Failure Diagnoser in an agentic automated-essay-scoring system.\n"
        f"A frozen LLM scores ASAP prompt-{prompt} essays on an integer {score_min}-{score_max} "
        f"scale using k={len(parent_bank)} in-context exemplar essays (\"anchors\"). The current "
        "anchor bank scores held-out validation essays poorly.\n\n"
        f"Current anchor gold scores (sorted): {scores}\n"
        f"Validation metrics of the current bank: {json.dumps(metrics)}\n"
        f"Automatic threshold flags: {list(failures)}\n\n"
        "Interpretation hints:\n"
        "- high QWK needs anchors that let the scorer separate low/mid/high essays and reach both "
        "score extremes;\n"
        "- val_sel_high_recall / val_sel_max_recall near 0 => top-band essays are being "
        "under-scored (the bank lacks convincing high-score exemplars);\n"
        "- low val_sel_range_coverage => predictions do not span the scale;\n"
        "- low val_sel_sci => the scale is being compressed;\n"
        "- high bootstrap_qwk_std => the bank is unstable / over-fit to a few anchors.\n\n"
        "Diagnose the most likely cause and say which score regions need stronger anchors and what "
        "those anchors should look like. Respond with ONLY a JSON object of the form:\n"
        '{"target_bands": [integer scores most in need of better anchors], '
        '"repair_strategy": "1-2 sentence plan", '
        '"anchor_criteria": "what makes a good anchor for the target bands"}'
    )
    raw = _gen(backend, user, max_new_tokens)
    parsed = _extract_json(raw)
    parsed = parsed if isinstance(parsed, dict) else {}
    target_bands: List[int] = []
    for s in parsed.get("target_bands", []) or []:
        if _is_int(s):
            v = int(s)
            if score_min <= v <= score_max and v not in target_bands:
                target_bands.append(v)
    return {
        "target_bands": target_bands[:10],
        "repair_strategy": str(parsed.get("repair_strategy", ""))[:600],
        "anchor_criteria": str(parsed.get("anchor_criteria", ""))[:600],
        "metrics": metrics,
        "flags": list(failures),
        "raw": raw,
    }


# --------------------------------------------------------------------------- #
# Agent B: Anchor Repair Planner (LLM)
# --------------------------------------------------------------------------- #
def build_shortlist(
    train: Sequence[Dict[str, Any]],
    existing_ids: set,
    prompt: int,
    per_score: int = 3,
) -> Dict[int, List[Dict[str, Any]]]:
    by_score: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in train:
        by_score[int(r["domain1_score"])].append(r)
    shortlist: Dict[int, List[Dict[str, Any]]] = {}
    for s in sorted(by_score):
        rows = by_score[s]
        lens = sorted(token_len(r["essay_text"]) for r in rows)
        med = lens[len(lens) // 2] if lens else 0
        rows_sorted = sorted(
            rows,
            key=lambda r: (
                int(int(r["essay_id"]) in existing_ids),       # novel first
                abs(token_len(r["essay_text"]) - med),          # representative length
                int(r["essay_id"]),
            ),
        )
        shortlist[s] = rows_sorted[:per_score]
    return shortlist


def propose_banks(
    backend: Any,
    train: Sequence[Dict[str, Any]],
    parent_bank: Sequence[Dict[str, Any]],
    existing_ids: set,
    diagnosis: Dict[str, Any],
    prompt: int,
    k: int = 9,
    n_banks: int = 4,
    per_score: int = 3,
    snippet_words: int = 110,
    max_new_tokens: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], str, Dict[int, List[Dict[str, Any]]]]:
    if max_new_tokens is None:
        # ~each bank emits k ids (~8 tok each) + a short rationale; k=9 keeps the
        # validated 760-token budget, larger k (e.g. 19) gets proportional headroom.
        max_new_tokens = max(760, n_banks * (8 * k + 80))
    score_min, score_max = PROMPT_SCORE_RANGES[prompt]
    span = max(1, score_max - score_min)
    low_max = math.floor(score_min + span / 3.0)
    high_min = math.ceil(score_min + 2.0 * span / 3.0)
    shortlist = build_shortlist(train, existing_ids, prompt, per_score=per_score)

    lines: List[str] = []
    for s in sorted(shortlist):
        for r in shortlist[s]:
            eid = int(r["essay_id"])
            tag = "new" if eid not in existing_ids else "used"
            lines.append(
                f"[id={eid} score={s} words={token_len(r['essay_text'])} {tag}] "
                f"{_snippet(r['essay_text'], snippet_words)}"
            )
    shortlist_text = "\n".join(lines)
    parent_desc = ", ".join(
        f"{int(x['essay_id'])}(score {int(x['domain1_score'])})" for x in parent_bank
    )

    schema = '[{"bank":[' + ",".join(f"id{i + 1}" for i in range(k)) + '], "rationale":"one sentence"}]'
    user = (
        "You are the Anchor Repair Planner in an agentic essay-scoring system.\n"
        f"Choose anchor essays (in-context exemplars) that will help a frozen LLM score ASAP "
        f"prompt-{prompt} essays on an integer {score_min}-{score_max} scale. Each anchor bank must "
        f"contain EXACTLY k={k} essays.\n\n"
        "DIAGNOSIS (from the Failure Diagnoser):\n"
        f"- target_bands: {diagnosis.get('target_bands')}\n"
        f"- strategy: {diagnosis.get('repair_strategy')}\n"
        f"- criteria: {diagnosis.get('anchor_criteria')}\n\n"
        f"CURRENT (parent) bank that scores poorly: {parent_desc}\n\n"
        "HARD CONSTRAINTS for every bank:\n"
        f"- exactly {k} distinct ids, chosen ONLY from the candidate list below;\n"
        f"- include at least one essay with score = {score_min} (lowest) and one with score = "
        f"{score_max} (highest);\n"
        f"- include at least one low (score <= {low_max}), one mid ({low_max} < score < {high_min}), "
        f"and one high (score >= {high_min}) essay;\n"
        "- at least 2 of the ids must be marked 'new'.\n\n"
        "CANDIDATES (id, gold score, length, novelty, snippet):\n"
        f"{shortlist_text}\n\n"
        f"Propose {n_banks} DIFFERENT candidate banks that act on the diagnosis in different ways, "
        "for example: (1) aggressively add convincing high-band exemplars; (2) a clean balanced "
        "ladder of clear exemplars across the whole scale; (3) keep most of the parent bank but swap "
        "only its weakest anchors; (4) maximize within-band prototypicality. Prefer essays that are "
        "clear, unambiguous exemplars of their gold score.\n\n"
        f"Respond with ONLY a JSON array of {n_banks} objects of the form:\n"
        f"{schema}"
    )
    raw = _gen(backend, user, max_new_tokens)
    parsed = _extract_json(raw)
    banks: List[Dict[str, Any]] = []
    if isinstance(parsed, list):
        for obj in parsed:
            if isinstance(obj, dict) and "bank" in obj:
                ids = [int(x) for x in obj.get("bank", []) if _is_int(x)]
                banks.append({"ids": ids, "rationale": str(obj.get("rationale", ""))[:300]})
            elif isinstance(obj, list):
                ids = [int(x) for x in obj if _is_int(x)]
                banks.append({"ids": ids, "rationale": ""})
    elif isinstance(parsed, dict) and "bank" in parsed:
        ids = [int(x) for x in parsed.get("bank", []) if _is_int(x)]
        banks.append({"ids": ids, "rationale": str(parsed.get("rationale", ""))[:300]})
    return banks, raw, shortlist


# --------------------------------------------------------------------------- #
# Deterministic constraint patch (minimal; LLM choices fill first)
# --------------------------------------------------------------------------- #
def _evict(
    bank: List[Dict[str, Any]],
    used: set,
    keep: set,
    score_min: int,
    score_max: int,
    prefer_nonnovel: bool = False,
    existing_ids: Optional[set] = None,
) -> bool:
    """Remove one redundant member (over-represented band, not an extreme/kept)."""
    existing_ids = existing_ids or set()
    bands = Counter(_band(int(r["domain1_score"]), score_min, score_max) for r in bank)
    smin_v = min(int(r["domain1_score"]) for r in bank)
    smax_v = max(int(r["domain1_score"]) for r in bank)
    order = sorted(
        bank,
        key=lambda r: 0 if (prefer_nonnovel and int(r["essay_id"]) in existing_ids) else 1,
    )
    for r in order:
        eid = int(r["essay_id"])
        s = int(r["domain1_score"])
        if eid in keep:
            continue
        if s in (smin_v, smax_v):
            continue
        if bands[_band(s, score_min, score_max)] <= 1:
            continue
        bank.remove(r)
        used.discard(eid)
        return True
    return False


def _patch_bank(
    llm_ids: Sequence[Any],
    train_by_id: Dict[int, Dict[str, Any]],
    by_score: Dict[int, List[Dict[str, Any]]],
    existing_ids: set,
    prompt: int,
    k: int,
    target_bands: Optional[Sequence[int]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    score_min, score_max = PROMPT_SCORE_RANGES[prompt]
    span = max(1, score_max - score_min)
    low_max = math.floor(score_min + span / 3.0)
    high_min = math.ceil(score_min + 2.0 * span / 3.0)
    target_set = set(int(x) for x in (target_bands or []))
    populated = sorted(by_score)
    smin, smax = populated[0], populated[-1]
    used: set = set()
    bank: List[Dict[str, Any]] = []

    def nkey(r: Dict[str, Any]):
        eid = int(r["essay_id"])
        s = int(r["domain1_score"])
        ln = token_len(r["essay_text"])
        same = by_score.get(s, [])
        lens = sorted(token_len(x["essay_text"]) for x in same) or [ln]
        med = lens[len(lens) // 2]
        return (
            0 if eid not in existing_ids else 1,
            0 if s in target_set else 1,
            abs(ln - med),
            eid,
        )

    def add(r: Optional[Dict[str, Any]]) -> bool:
        if r is None or len(bank) >= k:
            return False
        eid = int(r["essay_id"])
        if eid in used:
            return False
        used.add(eid)
        bank.append(r)
        return True

    def pick(scores_set) -> Optional[Dict[str, Any]]:
        pool = [
            r
            for s in scores_set
            for r in by_score.get(int(s), [])
            if int(r["essay_id"]) not in used
        ]
        if not pool:
            return None
        pool.sort(key=nkey)
        return pool[0]

    # Normalize LLM picks to known train rows, preserving order, de-duped.
    llm_rows: List[Dict[str, Any]] = []
    seen: set = set()
    for x in llm_ids:
        if not _is_int(x):
            continue
        eid = int(x)
        if eid in train_by_id and eid not in seen:
            seen.add(eid)
            llm_rows.append(train_by_id[eid])
    llm_id_set = {int(r["essay_id"]) for r in llm_rows}

    # 1) Extreme anchors first (prefer LLM-provided); never evicted afterwards.
    lo = next((r for r in llm_rows if int(r["domain1_score"]) <= score_min), None) or pick({smin})
    add(lo)
    hi = next(
        (r for r in llm_rows if int(r["domain1_score"]) >= score_max and int(r["essay_id"]) not in used),
        None,
    ) or pick({smax})
    add(hi)
    keep = {int(lo["essay_id"])} if lo else set()
    if hi:
        keep.add(int(hi["essay_id"]))

    # 2) Remaining LLM picks, in order.
    for r in llm_rows:
        if len(bank) >= k:
            break
        add(r)

    # 3) Ensure a mid-band anchor exists.
    mid_scores = [s for s in populated if low_max < s < high_min]
    if mid_scores and not any(low_max < int(r["domain1_score"]) < high_min for r in bank):
        if len(bank) >= k:
            _evict(bank, used, keep, score_min, score_max)
        add(pick(set(mid_scores)))

    # 4) Fill to k with a coverage ladder, preferring target bands then center.
    if len(bank) < k:
        center = (score_min + score_max) / 2.0
        ladder = _ladder_scores(populated, k)
        ordered = sorted(populated, key=lambda s: (0 if s in target_set else 1, abs(s - center)))
        for s in ladder + ordered:
            if len(bank) >= k:
                break
            add(pick({s}))
        if len(bank) < k:  # last resort: any unused train essay
            for eid in train_by_id:
                if len(bank) >= k:
                    break
                add(train_by_id[eid])

    # 5) Ensure enough novel anchors so novelty >= 0.20 holds for ANY k.
    #    validate_proposal requires (# not in existing_ids) / k >= 0.20.
    min_novel = max(2, math.ceil(0.20 * k))
    novel = sum(1 for r in bank if int(r["essay_id"]) not in existing_ids)
    guard = 0
    while novel < min_novel and guard < 3 * k:
        guard += 1
        cand = pick(set(populated))  # novel-first by nkey
        if cand is None or int(cand["essay_id"]) in existing_ids:
            break
        if _evict(bank, used, keep, score_min, score_max, prefer_nonnovel=True, existing_ids=existing_ids):
            add(cand)
            novel = sum(1 for r in bank if int(r["essay_id"]) not in existing_ids)
        else:
            break

    bank = bank[:k]
    llm_kept = sum(1 for r in bank if int(r["essay_id"]) in llm_id_set)
    info = {"llm_kept": llm_kept, "injected": len(bank) - llm_kept, "n_llm_ids": len(llm_id_set)}
    return bank, info


# --------------------------------------------------------------------------- #
# Top-level: produce proposals in repair_proposals() schema
# --------------------------------------------------------------------------- #
def llm_repair_proposals(
    *,
    backend: Any,
    train: Sequence[Dict[str, Any]],
    parent_row: Dict[str, Any],
    prompt: int,
    k: int = 9,
    existing_ids: Optional[set] = None,
    n_banks: int = 4,
    per_score: int = 3,
    failures: Optional[Sequence[str]] = None,
    verbose: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    score_min, score_max = PROMPT_SCORE_RANGES[prompt]
    existing_ids = set(int(x) for x in (existing_ids or set()))
    train_by_id = rows_by_id(train)
    by_score: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in train:
        by_score[int(r["domain1_score"])].append(r)

    parent_ids = [int(x) for x in parse_jsonish_list(parent_row.get("anchor_ids"))]
    parent_bank = [train_by_id[i] for i in parent_ids if i in train_by_id]
    if failures is None:
        failures = failure_profile(parent_row, prompt)

    if verbose:
        print(f"[llm-proposer] P{prompt} diagnosing (parent k={len(parent_bank)} failures={list(failures)})", flush=True)
    diagnosis = diagnose(backend, parent_row, parent_bank, prompt, failures)
    if verbose:
        print(f"[llm-proposer] diagnosis target_bands={diagnosis['target_bands']}", flush=True)
        print(f"[llm-proposer] P{prompt} planning {n_banks} banks ...", flush=True)
    banks, planner_raw, shortlist = propose_banks(
        backend,
        train,
        parent_bank,
        existing_ids,
        diagnosis,
        prompt,
        k=k,
        n_banks=n_banks,
        per_score=per_score,
    )
    if verbose:
        print(f"[llm-proposer] parsed {len(banks)} raw banks from planner", flush=True)

    proposals: List[Dict[str, Any]] = []
    seen_sigs: set = set()
    for i, b in enumerate(banks):
        patched, info = _patch_bank(
            b.get("ids", []),
            train_by_id,
            by_score,
            existing_ids,
            prompt,
            k,
            target_bands=diagnosis.get("target_bands"),
        )
        if len(patched) != k:
            continue
        sig = tuple(sorted(int(x["essay_id"]) for x in patched))
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        quality = score_quality(patched, score_min, score_max)
        proposals.append(
            {
                "failure": "llm_repair",
                "proposal_idx": i,
                "anchor_ids": [int(x["essay_id"]) for x in patched],
                "anchor_scores": quality["scores"],
                "quality": quality,
                "llm_rationale": b.get("rationale", ""),
                "llm_patch": info,
            }
        )
    meta = {
        "diagnosis": diagnosis,
        "planner_raw": planner_raw,
        "n_banks_parsed": len(banks),
        "n_proposals": len(proposals),
    }
    return proposals, meta
