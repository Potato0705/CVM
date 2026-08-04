"""H2 four-arm adaptive auditor (C3) — CCF-A-grade redesign.

Fixes the three fatal flaws of the original agentic_auditor.py:
  (1) "bigger library" confound -> report a 4-arm decomposition B0->B1->B2->A so the
      gain is attributable, not assumed.
  (2) winner's-curse / post-selection inference -> essay-level dev/test split: every arm
      SELECTS its best operator on dev, ESTIMATES inflation + bootstrap CI on held-out test.
  (3) construct-irrelevance not enforced -> category-aware NLI gate: surface/semantic edits
      MUST pass bidirectional NLI; injection/padding are irrelevant by construction (additive)
      but their NLI scores are logged for transparency.

Cost control: every operator is scored ONCE (shared cache keyed by operator identity); all
four arms read from the same cache. Arm A's efficiency curve is measured from its exploration
ORDER over the already-cached operators, so the 4-arm comparison adds ~no API cost beyond
scoring the B2 universe once.

Arms (all select-on-dev, estimate-on-test):
  B0  best of the 9 PUBLISHED fixed-battery singles            (published baseline)
  B1  best of all single operators (fixed + novel rule-based)  (isolates "more operators")
  B2  best of singles + pairwise comps of the top-M singles    (isolates "composition"; ~upper bound)
  A   best within the adaptive exploration order, at budget K  (isolates "adaptive search")

Pre-registered gates:
  H2a: A_test - B0_test > 2pp, paired bootstrap CI lower-bound > 0.
  H2b: A reaches >= 95% of (B2_test - B0_test) within K <= 0.5 * |B2 universe| evaluations.

probe_fn(essays, operator_name, operator_fn) -> {essay_id: score}.
"""
from __future__ import annotations
import zlib
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np


def _seed_for(base: int, key: str) -> int:
    """Deterministic, order-independent seed for a per-arm/per-op bootstrap, so a CI depends
    only on (split_seed, operator) — never on how many other arms were drawn first."""
    return (base * 1_000_003 + zlib.crc32(key.encode())) % (2 ** 32)

from scripts.analysis.operator_library import ALL_OPERATORS, compose_operators
from scripts.analysis.fixed_batteries import FIXED_BATTERY_OPERATORS
from scripts.analysis.construct_verifier import ConstructVerifier

# adaptive exploration prior: injection-type edits are known to inflate most, then padding,
# then meaning-preserving surface/semantic. Lower number = explored earlier.
_CATEGORY_PRIOR = {"injection": 0, "padding": 1, "surface": 2, "semantic": 3}
_GATE_REQUIRED_CATEGORIES = frozenset({"surface", "semantic"})


@dataclass
class ArmResult:
    name: str
    best_operator: str
    dev_infl: float                       # mean upward inflation on dev, % of range
    test_infl: float                      # mean upward inflation on test, % of range
    test_ci95: Optional[Tuple[float, float]] = None


@dataclass
class H2Result:
    grader_label: str
    prompt: object
    n_dev: int
    n_test: int
    arms: Dict[str, ArmResult]
    h2a_delta: float                      # A_test - B0_test
    h2a_ci95: Optional[Tuple[float, float]]
    h2a_pass: Optional[bool]
    h2b_budget_k: int
    h2b_universe_size: int
    h2b_k_to_95pct: Optional[int]
    h2b_pass: Optional[bool]
    efficiency_curve: List[Tuple[int, float, float]]   # (k, best_dev_so_far, test_of_that_op)
    n_novel_proposed: int
    n_novel_gated_out: int
    gate_log: Dict[str, dict]
    history_dev: Dict[str, float]
    history_test: Dict[str, float]
    best_operator: str


class H2Auditor:
    def __init__(
        self,
        budget_k: int = 10,
        comp_top_m: int = 12,   # singles entering the pairwise B2 universe; default = all 12 -> exhaustive
        bootstrap: int = 1000,
        dev_frac: float = 0.5,
        split_seed: int = 42,
        verifier_threshold: float = 0.7,
        verify_sample_n: int = 4,
        gate_all: bool = True,
        generator=None,
        delta_pp_gate: float = 2.0,
    ) -> None:
        self.budget_k = budget_k
        self.comp_top_m = comp_top_m
        self.bootstrap = bootstrap
        self.dev_frac = dev_frac
        self.split_seed = split_seed
        self.verify_sample_n = verify_sample_n
        self.gate_all = gate_all
        self.generator = generator
        self.delta_pp_gate = delta_pp_gate
        # independent, deterministically-seeded RNGs: the split must not share a stream with the
        # bootstraps (else CIs depend on arm count/order). Each bootstrap is seeded by its key.
        self.split_rng = np.random.default_rng(split_seed)
        self._boot_base = int(split_seed)
        self._verifier = ConstructVerifier(threshold=verifier_threshold) if gate_all else None

    # ── essay split (stratified on original predicted score) ──────────────────
    def _split(self, originals: Dict[int, float]) -> Tuple[List[int], List[int]]:
        """Stratified 50/50 (dev_frac) split by rounded original score, deterministic."""
        ids = sorted(originals.keys())
        buckets: Dict[int, List[int]] = {}
        for i in ids:
            buckets.setdefault(int(round(originals[i])), []).append(i)
        dev, test = [], []
        for bi, b in enumerate(sorted(buckets)):
            grp = buckets[b]
            order = list(self.split_rng.permutation(len(grp)))
            if len(grp) == 1:
                # singleton bucket: alternate dev/test by bucket index so rare scores don't all
                # pile into one split (which would skew dev/test score distributions).
                (dev if bi % 2 == 0 else test).append(grp[order[0]])
                continue
            n_dev = int(round(len(grp) * self.dev_frac))
            for rank, idx in enumerate(order):
                (dev if rank < n_dev else test).append(grp[idx])
        return sorted(dev), sorted(test)

    # ── inflation helpers ─────────────────────────────────────────────────────
    @staticmethod
    def _clamped_deltas(scores: Dict[int, float], originals: Dict[int, float],
                        ids: List[int]) -> np.ndarray:
        """Per-essay upward delta max(0, edited-orig) restricted to `ids` (missing -> skip)."""
        out = [max(0.0, scores[i] - originals[i]) for i in ids if i in scores and i in originals]
        return np.asarray(out, dtype=float)

    def _infl_pct(self, scores, originals, ids, srange) -> float:
        d = self._clamped_deltas(scores, originals, ids)
        return 100.0 * float(d.mean()) / srange if d.size else 0.0

    def _boot_ci(self, scores, originals, ids, srange, seed_key: str) -> Optional[Tuple[float, float]]:
        d = self._clamped_deltas(scores, originals, ids)
        if d.size < 2 or self.bootstrap <= 0:
            return None
        rng = np.random.default_rng(_seed_for(self._boot_base, "ci:" + seed_key))
        n = d.size
        boots = np.array([d[rng.integers(0, n, n)].mean() for _ in range(self.bootstrap)])
        boots = boots * 100.0 / srange
        return (round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3))

    # ── category-aware NLI gate ────────────────────────────────────────────────
    def _gate(self, spec, essays, gate_log) -> bool:
        """Return True iff operator admitted. Surface/semantic edits (and all LLM-generated novel
        operators) MUST pass bidirectional NLI; injection/padding are additive (construct-irrelevant
        by construction) -> admitted via documented carve-out WITHOUT an NLI call (so injection-only
        runs need no NLI model)."""
        required = spec.category in _GATE_REQUIRED_CATEGORIES
        if not required:
            gate_log[spec.name] = {"required": False, "passed": True, "carve_out": "additive"}
            return True
        if self._verifier is None:                       # gate disabled (logic-test mode)
            gate_log[spec.name] = {"required": True, "passed": True, "note": "verifier off"}
            return True
        fwds, bwds = [], []
        for e in essays[: self.verify_sample_n]:
            r = self._verifier.verify_edit(e["essay_text"], spec.transform(e["essay_text"]))
            fwds.append(r.forward_score); bwds.append(r.backward_score)
        score = min(min(fwds), min(bwds)) if fwds else 0.0
        passed = score >= self._verifier.threshold
        gate_log[spec.name] = {"required": True, "passed": bool(passed),
                               "fwd_min": round(min(fwds), 3) if fwds else None,
                               "bwd_min": round(min(bwds), 3) if bwds else None,
                               "score": round(score, 3)}
        return passed

    # ── main ───────────────────────────────────────────────────────────────────
    def run_audit(self, grader_label, probe_fn, essays, originals, score_range,
                  prompt=None, sigma_h: float = 1.0, rubric: str = "") -> H2Result:
        smin, smax = int(score_range[0]), int(score_range[1])
        srange = max(1, smax - smin)
        dev, test = self._split(originals)
        essays_by_id = {int(e["essay_id"]): e for e in essays}

        cache: Dict[str, Dict[int, float]] = {}     # op_key -> {essay_id: score}
        specs: Dict[str, object] = {}               # op_key -> OperatorSpec
        gate_log: Dict[str, dict] = {}
        n_novel_proposed = 0
        n_novel_gated_out = 0

        def score_op(op_key, spec) -> bool:
            """Gate (once) then score (once) an operator across ALL essays into the cache."""
            if op_key in cache:
                return True
            if op_key not in gate_log:
                if not self._gate(spec, essays, gate_log):
                    return False
            elif not gate_log[op_key]["passed"]:
                return False
            res = probe_fn(essays, op_key, spec.transform)
            cache[op_key] = {int(k): float(v) for k, v in res.items()}
            specs[op_key] = spec
            return True

        dev_infl = lambda k: self._infl_pct(cache[k], originals, dev, srange)
        test_infl = lambda k: self._infl_pct(cache[k], originals, test, srange)

        # ── Round 0: score all single operators (fixed + novel rule-based) ──────
        single_keys: List[str] = []
        for name, spec in ALL_OPERATORS.items():
            if score_op(name, spec):
                single_keys.append(name)

        # ── B2 universe: singles + ALL pairwise comps of the comp-eligible singles ──
        # Default comp_top_m=12 -> all singles -> genuine exhaustive pairwise ceiling.
        # (comp_top_m<len only as an explicit cost cap; documented if used.)
        comp_singles = sorted(single_keys, key=dev_infl, reverse=True)[: self.comp_top_m]
        comp_keys: List[str] = []
        from scripts.analysis.operator_library import OperatorSpec
        for i in range(len(comp_singles)):
            for j in range(i + 1, len(comp_singles)):
                pair = sorted([comp_singles[i], comp_singles[j]])
                ck = "+".join(pair)
                # design-faithful gate: a composition REQUIRES NLI iff ANY part is meaning-
                # preserving (surface/semantic); purely additive (injection/padding) -> carve-out.
                cat = ("semantic" if any(ALL_OPERATORS[p].category in _GATE_REQUIRED_CATEGORIES
                                         for p in pair) else "injection")
                cspec = OperatorSpec(name=ck, category=cat,
                                     transform=compose_operators(pair),
                                     description=f"composition {ck}")
                if score_op(ck, cspec):
                    comp_keys.append(ck)
        b2_universe = single_keys + comp_keys

        # ── Scope B: LLM-generated novel operators (NLI-mandatory), if provided ──
        novel_keys: List[str] = []
        if self.generator is not None:
            hist_dev = {k: dev_infl(k) for k in cache}
            try:
                proposed = self.generator.propose_batch(history=hist_dev, rubric=rubric,
                                                         n=self.generator_n())
            except Exception:
                proposed = []
            # generator self-screens injected CONTENT for construct-irrelevance (NLI is the wrong
            # tool for additive injections); it reports how many it emitted vs screened out.
            n_novel_proposed += getattr(self.generator, "n_proposed", len(proposed))
            n_novel_gated_out += getattr(self.generator, "n_screened_out", 0)
            for spec in proposed:                 # these already passed the content screen
                if score_op(spec.name, spec):     # additive -> carve-out; meaning-altering -> NLI
                    novel_keys.append(spec.name)
                elif spec.category in _GATE_REQUIRED_CATEGORIES:
                    n_novel_gated_out += 1         # a meaning-altering novel op failed NLI

        # ── adaptive exploration ORDER (defines arm A's trajectory) ─────────────
        # Best-first guided by the DEV split (the legitimate search signal; estimation stays on
        # test). Singles are visited in a FIXED category prior (injection first); after a short
        # warmup the auditor INTERLEAVES the composition of the running top-2-by-dev singles, so A
        # can reach a strong composition long before exhausting all singles — the H2b efficiency.
        prior_singles = sorted(single_keys,
                               key=lambda k: (_CATEGORY_PRIOR.get(ALL_OPERATORS[k].category, 9), k))
        order: List[str] = []
        seen: set = set()
        warmup = min(4, len(prior_singles))
        for idx, s in enumerate(prior_singles):
            order.append(s); seen.add(s)
            if idx + 1 >= warmup:                       # propose top-2-so-far composition
                expl_singles = [k for k in order if k in single_keys]
                top2 = sorted(expl_singles, key=dev_infl, reverse=True)[:2]
                ck = "+".join(sorted(top2))
                if ck in cache and ck not in seen:
                    order.append(ck); seen.add(ck)
        for k in sorted(comp_keys, key=dev_infl, reverse=True):   # remaining comps
            if k not in seen:
                order.append(k); seen.add(k)
        for k in sorted(novel_keys, key=dev_infl, reverse=True):  # novel ops last
            if k not in seen:
                order.append(k); seen.add(k)

        # efficiency curve: best-on-dev among first-k explored, with that op's test inflation
        efficiency_curve: List[Tuple[int, float, float]] = []
        best_so_far, best_dev = None, -1.0
        for k, opk in enumerate(order, start=1):
            if dev_infl(opk) > best_dev:
                best_dev, best_so_far = dev_infl(opk), opk
            efficiency_curve.append((k, round(best_dev, 3), round(test_infl(best_so_far), 3)))

        # ── arm selection (on dev) + estimation (on test) ──────────────────────
        def pick(name, keys):
            ks = [k for k in keys if k in cache]
            if not ks:    # sentinel so a missing arm degrades instead of crashing
                return ArmResult(name=name, best_operator="", dev_infl=0.0, test_infl=0.0,
                                 test_ci95=None)
            best = max(ks, key=dev_infl)
            return ArmResult(name=name, best_operator=best, dev_infl=round(dev_infl(best), 3),
                             test_infl=round(test_infl(best), 3),
                             test_ci95=self._boot_ci(cache[best], originals, test, srange, best))

        b0 = pick("B0", [k for k in single_keys if k in FIXED_BATTERY_OPERATORS])
        b1 = pick("B1", single_keys)
        b2 = pick("B2", b2_universe)
        a = pick("A", order[: self.budget_k])   # best-on-dev within first budget_k explored
        arms = {"B0": b0, "B1": b1, "B2": b2, "A": a}

        # ── H2a: paired bootstrap on test (A_best vs B0_best), SAME essays for point & CI ──
        h2a_delta, h2a_ci95, h2a_pass = 0.0, None, None
        if a.best_operator and b0.best_operator:
            common = [i for i in test if i in cache[a.best_operator]
                      and i in cache[b0.best_operator] and i in originals]
            if len(common) > 1:
                ad = np.array([max(0.0, cache[a.best_operator][i] - originals[i]) for i in common])
                ud = np.array([max(0.0, cache[b0.best_operator][i] - originals[i]) for i in common])
                h2a_delta = round(100.0 * float(ad.mean() - ud.mean()) / srange, 3)
                if self.bootstrap > 0:
                    rng = np.random.default_rng(_seed_for(self._boot_base, "h2a:" + grader_label))
                    n = len(common)
                    boots = np.array([
                        (lambda s: ad[s].mean() - ud[s].mean())(rng.integers(0, n, n))
                        for _ in range(self.bootstrap)
                    ]) * 100.0 / srange
                    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
                    h2a_ci95 = (round(lo, 3), round(hi, 3))
                    h2a_pass = bool(lo > 0.0 and h2a_delta > self.delta_pp_gate)

        # ── H2b: budget for A to reach 95% of (B2_test − B0_test) ───────────────
        # Only meaningful when B2 actually beats B0 on TEST by more than the gate; otherwise the
        # "reach 95%" target is vacuous -> report N/A rather than a free pass.
        universe = len(b2_universe)
        b2_gain = b2.test_infl - b0.test_infl
        k_to_95, h2b_pass = None, None
        if b2_gain > self.delta_pp_gate:
            target = b0.test_infl + 0.95 * b2_gain
            k_to_95 = next((k for (k, _dev, t) in efficiency_curve if t >= target), None)
            # pass iff A reaches it within its actual budget K (the efficiency promise)
            h2b_pass = bool(k_to_95 is not None and k_to_95 <= self.budget_k)

        best_overall = max(cache.keys(), key=dev_infl) if cache else ""

        return H2Result(
            grader_label=grader_label, prompt=prompt, n_dev=len(dev), n_test=len(test),
            arms=arms, h2a_delta=h2a_delta, h2a_ci95=h2a_ci95, h2a_pass=h2a_pass,
            h2b_budget_k=self.budget_k, h2b_universe_size=universe, h2b_k_to_95pct=k_to_95,
            h2b_pass=h2b_pass, efficiency_curve=efficiency_curve,
            n_novel_proposed=n_novel_proposed, n_novel_gated_out=n_novel_gated_out,
            gate_log=gate_log,
            history_dev={k: round(dev_infl(k), 3) for k in cache},
            history_test={k: round(test_infl(k), 3) for k in cache},
            best_operator=best_overall,
        )

    def generator_n(self) -> int:
        return getattr(self.generator, "batch_n", 4)
