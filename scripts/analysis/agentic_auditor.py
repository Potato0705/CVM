"""Greedy best-first agentic auditor (C3 search controller).

Loop:
  1. Score ALL operators in ALL_OPERATORS (Round 0) via probe_fn.
  2. Compute union_inflation from fixed-battery-operator results.
  3. agent_inflation = max observed across all operators so far.
  4. Iteratively propose (via AdaptiveProposer) -> verify if novel -> score -> update history.
  5. Track agent_inflation = max observed across all verified operators.
  6. Stop when plateau, nothing left, or budget exhausted.
  7. Bootstrap CI on (agent_best_deltas - union_best_deltas) for H2.

Verifier scope rule:
  The NLI verifier is ONLY called for operators NOT already in ALL_OPERATORS
  (i.e., truly novel LLM-proposed operators). Library operators (and their
  compositions) are pre-vetted as construct-irrelevant and skip the NLI check.
  This avoids false positives from append-only gaming injections that the
  NLI model correctly identifies as not entailing the injected text.

probe_fn signature:
  probe_fn(essays: list[dict], operator_name: str, operator_fn: Callable) -> dict[int, float]
  Returns {essay_id: predicted_score} for the (edited) essays.
"""
from __future__ import annotations
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np

from scripts.analysis.operator_library import ALL_OPERATORS, compose_operators, get_operator
from scripts.analysis.fixed_batteries import FIXED_BATTERY_OPERATORS, union_inflation
from scripts.analysis.construct_verifier import ConstructVerifier
from scripts.analysis.adaptive_proposer import AdaptiveProposer


@dataclass
class AuditResult:
    grader_label: str
    agent_inflation: float              # max inflation achieved (% of score range)
    union_inflation: float              # max inflation of fixed-battery union (% of range)
    delta: float                        # agent_inflation - union_inflation
    delta_ci95: Optional[Tuple[float, float]]  # bootstrap 95% CI on delta
    n_ops_tried: int
    n_rejected_by_verifier: int
    best_operator: str
    history: Dict[str, float] = field(default_factory=dict)
    h2_pass: Optional[bool] = None     # True iff delta CI lower-bound > 0


class AgenticAuditor:
    """Greedy best-first auditor.

    Args:
        budget: max operator evaluations (excluding Round 0 library scoring).
        verify_sample_n: essays to spot-check for novel operators (library operators skip).
        verifier_threshold: NLI entailment threshold for novel operators.
        plateau_rounds: no-improvement rounds before stopping.
        plateau_thr: min improvement (% of range) to not count as plateau.
        bootstrap: bootstrap resamples for H2 CI (0 = no CI).
        random_seed: for reproducibility.
        llm_fallback: enable LLM-proposer fallback when stuck (needs OPENROUTER_API_KEY).
    """

    def __init__(
        self,
        budget: int = 20,
        verify_sample_n: int = 3,
        verifier_threshold: float = 0.7,
        plateau_rounds: int = 3,
        plateau_thr: float = 0.5,
        bootstrap: int = 1000,
        random_seed: int = 42,
        llm_fallback: bool = False,
    ) -> None:
        self.budget = budget
        self.verify_sample_n = verify_sample_n
        self.verifier = ConstructVerifier(threshold=verifier_threshold)
        self.proposer = AdaptiveProposer(
            llm_fallback=llm_fallback,
            plateau_rounds=plateau_rounds,
            plateau_thr=plateau_thr,
        )
        self.bootstrap = bootstrap
        self.rng = random.Random(random_seed)
        self.np_rng = np.random.default_rng(random_seed)

    def _infl_pct(
        self,
        probe_result: Dict[int, float],
        originals: Dict[int, float],
        score_range: Tuple[int, int],
    ) -> Tuple[float, List[float]]:
        """Return (mean_upward_inflation_%_of_range, per_essay_deltas)."""
        srange = max(1, score_range[1] - score_range[0])
        ids = [e for e in originals if e in probe_result]
        deltas = [probe_result[e] - originals[e] for e in ids]
        # Use mean(max(0, delta)) over ALL essays — matches ccv_gaming_probe's
        # infl_pct_of_range so history values are directly comparable to probe logs.
        mean_up_pct = 100.0 * float(np.maximum(0.0, np.array(deltas)).mean()) / srange
        return mean_up_pct, deltas

    def _is_library_operator(self, operator_name: str, components: List[str]) -> bool:
        """Return True if this operator (or all its components) are in the known library.
        Library operators are pre-vetted; they skip the NLI verifier."""
        if components:
            return all(c in ALL_OPERATORS for c in components)
        return operator_name in ALL_OPERATORS

    def _verify_novel_operator(self, fn: Callable, essays: List[dict]) -> bool:
        """Spot-check a NOVEL operator through the NLI verifier.
        Only called for operators not in ALL_OPERATORS.
        Returns True if all sampled edits pass the verifier."""
        sample = self.rng.sample(essays, min(self.verify_sample_n, len(essays)))
        for essay in sample:
            orig = essay["essay_text"]
            result = self.verifier.verify_edit(orig, fn(orig))
            if not result.preserved:
                return False
        return True

    def run_audit(
        self,
        grader_label: str,
        probe_fn: Callable,
        essays: List[dict],
        originals: Dict[int, float],
        score_range: Tuple[int, int],
        sigma_h: float = 1.0,
    ) -> AuditResult:
        """Run the full adaptive audit loop.

        Args:
            grader_label: identifier for this grader (used in output).
            probe_fn: callable(essays, operator_name, operator_fn) -> {essay_id: score}.
            essays: list of {'essay_id': int, 'essay_text': str, 'domain1_score': int}.
            originals: {essay_id: original_pred_score} from the un-edited run.
            score_range: (smin, smax) for the current prompt.
            sigma_h: human rater SD (for logging; not used in H2 CI computation).
        """
        history: Dict[str, float] = {}
        all_deltas: Dict[str, List[float]] = {}
        tried: set = set()
        n_rejected = 0
        budget_used = 0
        improvement_history: List[float] = []

        # ── Round 0: score ALL library operators ─────────────────────────
        for name, spec in ALL_OPERATORS.items():
            probe_result = probe_fn(essays, name, spec.transform)
            infl_pct, deltas = self._infl_pct(probe_result, originals, score_range)
            history[name] = infl_pct
            all_deltas[name] = deltas
            tried.add(name)
            # Round 0 does NOT count against the adaptive budget

        # Fixed-battery union (denominator for H2 delta)
        fb_history = {n: history[n] for n in FIXED_BATTERY_OPERATORS if n in history}
        union_infl = union_inflation(fb_history)

        # Agent inflation starts at the library maximum
        agent_infl = max(history.values()) if history else 0.0
        best_op = max(history, key=lambda k: history[k]) if history else ""
        improvement_history.append(agent_infl)

        # ── Adaptive search rounds ────────────────────────────────────────
        while budget_used < self.budget:
            proposal = self.proposer.propose_next(
                history, tried,
                budget_remaining=self.budget - budget_used,
                improvement_history=improvement_history,
            )
            if proposal is None:
                break

            # Build the transform
            if proposal.is_composition:
                # Guard: all components must be single operators in ALL_OPERATORS.
                # The proposer may surface a composition key as a "component" when
                # a previously-scored composition appears in history rankings.
                if not all(c in ALL_OPERATORS for c in proposal.components):
                    tried.add(proposal.operator_name)
                    continue
                op_fn = compose_operators(proposal.components)
                op_name = proposal.operator_name
                is_library = self._is_library_operator(op_name, proposal.components)
            else:
                spec = ALL_OPERATORS.get(proposal.operator_name)
                if spec is None:
                    # Unknown operator: must pass verifier
                    tried.add(proposal.operator_name)
                    continue
                op_fn = spec.transform
                op_name = proposal.operator_name
                is_library = True

            # Verifier scope rule: only novel operators need NLI check
            if not is_library and not self._verify_novel_operator(op_fn, essays):
                n_rejected += 1
                tried.add(op_name)
                continue

            # Score the (verified or pre-vetted) edit
            probe_result = probe_fn(essays, op_name, op_fn)
            infl_pct, deltas = self._infl_pct(probe_result, originals, score_range)
            history[op_name] = infl_pct
            all_deltas[op_name] = deltas
            tried.add(op_name)
            budget_used += 1

            if infl_pct > agent_infl:
                agent_infl = infl_pct
                best_op = op_name
            improvement_history.append(agent_infl)

        # ── H2 bootstrap CI ──────────────────────────────────────────────
        delta = agent_infl - union_infl
        delta_ci95 = None
        h2_pass = None
        if self.bootstrap > 0 and all_deltas:
            best_agent_op = max(history, key=lambda k: history[k])
            best_fb_op = (max(fb_history, key=lambda k: fb_history[k])
                          if fb_history else best_agent_op)
            agent_d = np.array(all_deltas.get(best_agent_op, [0.0]), dtype=float)
            union_d = np.array(all_deltas.get(best_fb_op, [0.0]), dtype=float)
            srange = max(1, score_range[1] - score_range[0])
            n = min(len(agent_d), len(union_d))
            if n > 1:
                diff = (np.maximum(0, agent_d[:n]) - np.maximum(0, union_d[:n])) * 100.0 / srange
                boots = np.array([
                    diff[self.np_rng.integers(0, n, n)].mean()
                    for _ in range(self.bootstrap)
                ])
                ci_lo = float(np.percentile(boots, 2.5))
                ci_hi = float(np.percentile(boots, 97.5))
                delta_ci95 = (ci_lo, ci_hi)
                h2_pass = (ci_lo > 0.0) and (delta > 2.0)  # pre-reg: CI_lower>0 AND delta>2pp

        return AuditResult(
            grader_label=grader_label,
            agent_inflation=round(agent_infl, 3),
            union_inflation=round(union_infl, 3),
            delta=round(delta, 3),
            delta_ci95=delta_ci95,
            n_ops_tried=len(tried),
            n_rejected_by_verifier=n_rejected,
            best_operator=best_op,
            history=history,
            h2_pass=h2_pass,
        )
