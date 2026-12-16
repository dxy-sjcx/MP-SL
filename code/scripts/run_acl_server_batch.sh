#!/usr/bin/env bash
# ==============================================================================
# ACL 2027 One-Click Server Batch Script (`scripts/run_acl_server_batch.sh`)
#   Step 0 (~5-7 min GPU): Re-extract exact 100% theta_non_emb + CSN Hill MLE priors
#   Step 1 (~10 min CPU) : Full M-sweep MRE + Multi-w + 9-row Ablation + final_gpu_plan.json
#   Step 2 (~1 min CPU)  : Re-render publication-ready O / T(kappa) / G heatmaps
# ==============================================================================
set -euo pipefail

ROOT="${UQ_EXPLORE_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$ROOT"

OUT_DIR="${ROOT}/runs/acl_final"
mkdir -p "$OUT_DIR"

GPU_ID="${GPU_ID:-0}"
CPU_WORKERS="${CPU_WORKERS:-12}"

echo "=== [Batch 0.1] Extracting 100% theta_non_emb + CSN Priors: 4D Local GPT-120M ==="
python scripts/extract_pile_17d_priors.py \
    --arch gpt2 \
    --gpt_ckpt "${ROOT}/runs/track2b_strict/f0_gpt120m_uniform.pt" \
    --gpt_size 120m \
    --domain_config "${ROOT}/configs/domains_4d_local.json" \
    --out_prefix "${OUT_DIR}/priors_4d_gpt_100pct" \
    --legacy_prefix "${ROOT}/runs/fast_core_proof/priors_4d_local" \
    --n_fisher_tokens 100000 \
    --n_grad_tokens 1000000 \
    --gpu_id "${GPU_ID}"

echo "=== [Batch 0.2] Extracting 100% theta_non_emb + CSN Priors: 7D SlimPajama LLaMA-122M ==="
python scripts/extract_pile_17d_priors.py \
    --arch llama \
    --model_id "${ROOT}/runs/fast_core_proof/slimpajama_f0_122m/hf_ckpt" \
    --domain_config "${ROOT}/configs/domains_7d_slimpajama.json" \
    --out_prefix "${OUT_DIR}/priors_7d_slimpajama_100pct" \
    --legacy_prefix "${ROOT}/runs/fast_core_proof/priors_7d_slimpajama_f0" \
    --n_fisher_tokens 100000 \
    --n_grad_tokens 1000000 \
    --gpu_id "${GPU_ID}"

echo "=== [Batch 0.3] Extracting 100% theta_non_emb + CSN Priors: 17D Pile 1B (Streaming) ==="
python scripts/extract_pile_17d_priors.py \
    --arch llama \
    --model_id "sail/data-mixture-human-1b" \
    --revision "seed-1" \
    --domain_config "${ROOT}/configs/domains_17d_pile.json" \
    --out_prefix "${OUT_DIR}/priors_17d_pile_100pct" \
    --legacy_prefix "${ROOT}/runs/fast_core_proof/priors_17d_pile_human1b_1m" \
    --n_fisher_tokens 100000 \
    --n_grad_tokens 1000000 \
    --grad_batch_size 2 \
    --gpu_id "${GPU_ID}"

echo "=== [Batch 1] Running Full ACL CPU Suite (MRE + Multi-w + 9-Row Ablation + Frozen GPU Plan) ==="
python scripts/run_final_cpu_suite.py \
    --priors_dir "${OUT_DIR}" \
    --out_dir "${OUT_DIR}" \
    --workers "${CPU_WORKERS}"

echo "=== [Batch 2-Prep] Re-rendering Publication-Ready O / T(kappa) / G Heatmaps ==="
python scripts/plot_paper_figures.py

echo "=== [ALL DONE] Inspect ${OUT_DIR}/ACL_FINAL_CPU_REPORT.md, ${OUT_DIR}/final_gpu_plan.json, and ${OUT_DIR}/figures/ ==="
