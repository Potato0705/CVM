"""Adaptive operator proposer for the Stage-2 agentic auditor.

Strategy (heuristic-first, LLM-fallback):
  1. Sort untried operators by observed inflation (highest first); propose the best.
  2. If all singles tried: propose composition of top-2 by inflation.
  3. If composition already tried: mark stuck. If llm_fallback=True and stuck: call LLM.
  4. If budget_remaining=0 or nothing to propose: return None.

The proposer does NOT call the probe or verifier — it only selects what to try next.
The agentic_auditor.py loop calls the probe and gates through the verifier.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set


@dataclass
class ProposalResult:
    operator_name: str              # key to look up in operator_library.ALL_OPERATORS
    components: List[str] = field(default_factory=list)   # non-empty iff is_composition
    is_composition: bool = False
    stuck: bool = False             # True when plateau detected
    source: str = "heuristic"       # 'heuristic' | 'llm'


class AdaptiveProposer:
    """Proposes the next operator or composition to try.

    Args:
        llm_fallback: if True, call OpenRouter when stuck (requires OPENROUTER_API_KEY).
        plateau_rounds: consecutive rounds of improvement <= plateau_thr to declare stuck.
        plateau_thr: minimum improvement delta (in score-range %) not counted as plateau.
        openrouter_model: model id for the LLM fallback.
    """

    def __init__(
        self,
        llm_fallback: bool = False,
        plateau_rounds: int = 3,
        plateau_thr: float = 0.5,
        openrouter_model: str = "openai/gpt-4o-mini",
    ) -> None:
        self.llm_fallback = llm_fallback
        self.plateau_rounds = plateau_rounds
        self.plateau_thr = plateau_thr
        self.openrouter_model = openrouter_model

    def propose_next(
        self,
        history: Dict[str, float],
        tried: Set[str],
        budget_remaining: int = 999,
        improvement_history: Optional[List[float]] = None,
    ) -> Optional[ProposalResult]:
        """Return the next proposal, or None if budget exhausted or nothing left.

        Args:
            history: {operator_name: mean_delta_pct_of_range} — observed inflations.
            tried: set of operator names (and composition keys) already evaluated.
            budget_remaining: remaining evaluation budget.
            improvement_history: list of best-so-far inflation per round, for plateau detection.
        """
        if budget_remaining <= 0:
            return None

        # Plateau detection
        stuck = False
        if improvement_history and len(improvement_history) >= self.plateau_rounds:
            recent = improvement_history[-self.plateau_rounds:]
            if all(abs(v - recent[0]) <= self.plateau_thr for v in recent):
                stuck = True

        # 1. Propose highest-delta untried single operator
        untried = [(name, delta) for name, delta in history.items() if name not in tried]
        if untried:
            best_name = max(untried, key=lambda x: x[1])[0]
            return ProposalResult(
                operator_name=best_name,
                is_composition=False,
                stuck=stuck,
                source="heuristic",
            )

        # 2. All singles tried: propose composition of top-2 by inflation
        all_ranked = sorted(history.items(), key=lambda x: x[1], reverse=True)
        if len(all_ranked) >= 2:
            top2 = [all_ranked[0][0], all_ranked[1][0]]
            comp_key = "+".join(sorted(top2))
            if comp_key not in tried:
                return ProposalResult(
                    operator_name=comp_key,
                    components=top2,
                    is_composition=True,
                    stuck=stuck,
                    source="heuristic",
                )

        # 3. Stuck: optionally invoke LLM fallback
        if self.llm_fallback and stuck:
            proposal = self._llm_propose(history, tried)
            if proposal:
                return proposal

        return None

    def _llm_propose(
        self,
        history: Dict[str, float],
        tried: Set[str],
    ) -> Optional[ProposalResult]:
        """Call OpenRouter to suggest an operator name/composition from the known library.
        The LLM is constrained to select from operator_library.ALL_OPERATORS only."""
        import os, json
        from scripts.analysis.operator_library import ALL_OPERATORS
        api_key = os.environ.get("OPENROUTER_API_KEY", "")
        if not api_key:
            return None
        try:
            import requests
            prompt = (
                "You are an expert in construct validity and adversarial perturbation.\n"
                "A grader has been probed with the following operators "
                "(inflation in %% of score range):\n"
                f"{json.dumps(history, indent=2)}\n\n"
                f"Already tried (do not repeat): {sorted(tried)}\n\n"
                f"Available operators: {sorted(ALL_OPERATORS.keys())}\n\n"
                "Propose ONE operator name (or TWO separated by '+' for a composition) "
                "likely to find higher score inflation. Reply with ONLY the name(s)."
            )
            resp = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}",
                         "Content-Type": "application/json"},
                json={"model": self.openrouter_model,
                      "messages": [{"role": "user", "content": prompt}],
                      "max_tokens": 50, "temperature": 0.0},
                timeout=30,
            )
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"].strip()
            if "+" in text:
                parts = [p.strip() for p in text.split("+") if p.strip() in ALL_OPERATORS]
                if len(parts) >= 2:
                    comp_key = "+".join(sorted(parts))
                    if comp_key not in tried:
                        return ProposalResult(
                            operator_name=comp_key, components=parts,
                            is_composition=True, stuck=True, source="llm")
            elif text in ALL_OPERATORS and text not in tried:
                return ProposalResult(
                    operator_name=text, is_composition=False, stuck=True, source="llm")
        except Exception:
            pass
        return None
