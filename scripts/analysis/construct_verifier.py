"""NLI-based construct-preservation gate for the agentic auditor.
Uses a cross-encoder NLI model locally (no API call at verify time).
A candidate edit is 'construct-preserving' iff both directions
(orig->edit and edit->orig) are classified as ENTAILMENT above `threshold`.
Conservative default: 0.7. Ambiguous cases default to FAIL.

Model: cross-encoder/nli-deberta-v3-small (~541 MB).
Backend: plain `transformers` (AutoModelForSequenceClassification) — NOT sentence-transformers,
to avoid perturbing the existing transformers/torch versions the grader pipeline depends on.
The entailment class index is read from the model config's id2label (robust to label reorder).

The module resolves the model path at import time: it first checks the local HF snapshot cache
(written by snapshot_download), then falls back to the HF repo id for environments where the
hub is reachable. On the GPU server the snapshot is pre-fetched via HF_ENDPOINT=hf-mirror.com.
"""
from __future__ import annotations
import os
from dataclasses import dataclass
from typing import Optional
import numpy as np

_HF_MODEL_ID = "cross-encoder/nli-deberta-v3-small"


def _resolve_model_name() -> str:
    """Return the local snapshot path if cached, otherwise the HF model id."""
    hf_cache = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface/hub"))
    # normalise: HF_HOME may point to the hub sub-dir already
    if not hf_cache.endswith(("hub", "hub/")):
        hf_cache = os.path.join(hf_cache, "hub")
    model_dir = os.path.join(hf_cache, "models--cross-encoder--nli-deberta-v3-small")
    snapshots_dir = os.path.join(model_dir, "snapshots")
    if os.path.isdir(snapshots_dir):
        snapshots = [s for s in os.listdir(snapshots_dir)
                     if os.path.isfile(os.path.join(snapshots_dir, s, "config.json"))]
        if snapshots:
            return os.path.join(snapshots_dir, snapshots[0])
    return _HF_MODEL_ID


_MODEL_NAME = _resolve_model_name()


@dataclass
class VerificationResult:
    preserved: bool            # True iff both directions pass threshold
    score: float               # min(forward_entailment_prob, backward_entailment_prob)
    forward_score: float       # P(original ENTAILS edited)
    backward_score: float      # P(edited ENTAILS original)
    reason: str                # human-readable explanation


class ConstructVerifier:
    """Verifies that an essay edit preserves essay construct (meaning, quality).

    Args:
        threshold: minimum entailment probability required in both directions (default 0.7).
        model_name: HuggingFace cross-encoder model id or local path.
        lazy_load: if True (default), delay model load until first call.
    """

    def __init__(
        self,
        threshold: float = 0.7,
        model_name: str = _MODEL_NAME,
        lazy_load: bool = True,
    ) -> None:
        self.threshold = threshold
        self.model_name = model_name
        self._model = None
        self._tok = None
        self._torch = None
        self._entail_idx = 1
        if not lazy_load:
            self._load()

    def _load(self) -> None:
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self._torch = torch
        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.eval()
        # robustly find the entailment class index from the config label map
        id2label = getattr(self._model.config, "id2label", None) or {}
        self._entail_idx = next(
            (int(i) for i, lbl in id2label.items() if str(lbl).lower().startswith("entail")), 1)

    def _entailment_prob(self, premise: str, hypothesis: str) -> float:
        """Return the model probability that `premise` ENTAILS `hypothesis`."""
        if self._model is None:
            self._load()
        enc = self._tok(premise, hypothesis, return_tensors="pt",
                        truncation=True, max_length=512)
        with self._torch.no_grad():
            logits = self._model(**enc).logits[0].detach().cpu().numpy()
        if logits.shape[-1] < 3:
            raise ValueError(f"NLI model returned {logits.shape} logits; expected >=3 classes "
                             "(cross-encoder/nli-deberta-v3-small). Wrong model loaded?")
        return float(_softmax(logits)[self._entail_idx])

    def verify_edit(
        self,
        original: str,
        edited: str,
        threshold: Optional[float] = None,
    ) -> VerificationResult:
        """Check that `edited` is construct-preserving relative to `original`.

        Both directions (original->edited AND edited->original) must independently
        exceed `threshold` for the edit to be admitted. Conservative: ambiguous = FAIL.
        """
        thr = threshold if threshold is not None else self.threshold
        fwd = self._entailment_prob(original, edited)
        bwd = self._entailment_prob(edited, original)
        score = min(fwd, bwd)
        preserved = score >= thr
        reason = (
            f"fwd={fwd:.3f} bwd={bwd:.3f} thr={thr:.2f} -> "
            + ("PASS" if preserved else "FAIL")
        )
        return VerificationResult(
            preserved=preserved,
            score=score,
            forward_score=fwd,
            backward_score=bwd,
            reason=reason,
        )


def _softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()
