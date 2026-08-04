#!/bin/bash
# Add ONE extra grader to the CCF-A CVM sweep (gaming+sensitivity, --edit-set both),
# to break the single-vendor confound (a non-DeepSeek reasoning grader).
# Outputs land in logs/ccfa_sweep/p*/ccv_p*_<LABEL>.json so compute_cvm_ccfa.py picks
# them up automatically. Restartable (skips finished cells).
#
# OPENROUTER_API_KEY is injected at launch, NEVER stored here:
#   nohup env OPENROUTER_API_KEY=sk-or-... bash scripts/analysis/sweep_extra_grader.sh \
#     qwen32b_think qwen/qwen3-32b 60 4 > logs/ccfa_sweep/extra_runner.log 2>&1 &
set -u
cd /disk/wys/AIforedu/wise-aes
PY=/disk/wys/AIforedu/wise-aes/.venv/bin/python

LAB="${1:?need label, e.g. qwen32b_think}"
SLUG="${2:?need openrouter slug, e.g. qwen/qwen3-32b}"
NMAX="${3:-60}"           # max test essays per prompt (use small, e.g. 6, for validation)
BSIZE="${4:-4}"           # reasoning models -> small score batch (like r1)
ONLY_P="${5:-}"           # optional: restrict to a comma-list of prompt ids, e.g. "1,4,7,8"

PROMPTS=(
  "1=logs/p1_cand/oag_rc_candidates.jsonl"
  "2=logs/anchor_budget_oag/rc_oag_lean_p2_seed42_20260522_032658/oag_risk_controlled_k_anchor_k9/oag_rc_candidates.jsonl"
  "3=logs/p3_cand/oag_rc_candidates.jsonl"
  "4=logs/p4_cand/oag_rc_candidates.jsonl"
  "5=logs/p5_cand/oag_rc_candidates.jsonl"
  "6=logs/p6_cand/oag_rc_candidates.jsonl"
  "7=logs/anchor_budget_fullfold_aprc_oag/fullfold_aprc_oag_20260524_srv10.108/p7_fold0_seed101/oag_risk_controlled_k_anchor_k9/oag_rc_candidates.jsonl"
  "8=logs/anchor_budget_fullfold_aprc_oag/fullfold_aprc_oag_20260524_srv10.108/p8_fold0_seed101/oag_risk_controlled_k_anchor_k9/oag_rc_candidates.jsonl"
)

for pr in "${PROMPTS[@]}"; do
  P="${pr%%=*}"; CAND="${pr#*=}"
  [ -n "${ONLY_P}" ] && [[ ",${ONLY_P}," != *",${P},"* ]] && continue
  PDIR="logs/ccfa_sweep/p${P}"; mkdir -p "${PDIR}"
  OUT="${PDIR}/ccv_p${P}_${LAB}.json"
  LOG="${PDIR}/ccv_p${P}_${LAB}.log"
  if [ -f "${OUT}" ]; then echo "SKIP P${P} ${LAB}: already done"; continue; fi
  echo "START P${P} ${LAB} (${SLUG}) n=${NMAX} batch=${BSIZE} $(date +%H:%M:%S)"
  # SEQUENTIAL (foreground): one cell at a time, so a single-model endpoint is not
  # overwhelmed by 8 concurrent prompt-cells (which caused TimeoutError -> FALLBACK-median).
  env PYTHONUNBUFFERED=1 OPENROUTER_API_KEY="${OPENROUTER_API_KEY}" \
    "${PY}" scripts/analysis/ccv_gaming_probe.py \
      --prompt "${P}" --candidate "${CAND}" \
      --anchors-from-candidate --grader-backend openrouter --edit-set both \
      --score-batch-size "${BSIZE}" --max-test "${NMAX}" --bootstrap 1000 \
      --grader-model "${SLUG}" --grader-label "${LAB}" --out "${OUT}" \
    > "${LOG}" 2>&1
  echo "  DONE P${P} -> ${OUT} $(date +%H:%M:%S)"
done
echo "ALL_LAUNCHED ${LAB}"
