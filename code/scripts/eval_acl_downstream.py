"""
ACL 2027 Downstream Zero-Shot / Few-Shot NLP Evaluation Runner (`scripts/eval_acl_downstream.py`).

Evaluates trained `LLaMA-310M / 20B` (and any HuggingFace causal-LM checkpoint directory)
across 8 standard 300M/500M-sensitive NLP benchmarks via `lm-evaluation-harness`:
  lambada_openai, hellaswag, piqa, arc_easy, sciq, winogrande, boolq, openbookqa.

Outputs:
  - Per-checkpoint JSON metrics
  - Paper-ready ACL Markdown comparison table (`acl_downstream_summary.md` & `.json`)

Example usage on GPU server:
  python scripts/eval_acl_downstream.py \
      --checkpoints Uniform=/path/to/sp310m_00_Uniform/hf_ckpt \
                    DZ_M5=/path/to/sp310m_01_DZ_M5/hf_ckpt \
                    DZ_M48=/path/to/sp310m_02_DZ_M48/hf_ckpt \
                    RegMix_M48=/path/to/sp310m_04_RegMix_M48/hf_ckpt \
                    MP-SL_M5=/path/to/sp310m_mpsl_m5/hf_ckpt \
                    MP-SL_M48=/path/to/sp310m_mpsl_m48/hf_ckpt \
      --out_dir runs/acl_final/downstream_310m \
      --batch_size 32
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

DEFAULT_TASKS = [
    "lambada_openai",
    "hellaswag",
    "piqa",
    "arc_easy",
    "sciq",
    "winogrande",
    "boolq",
    "openbookqa",
]


def _pick_metric(task_res: Dict[str, object]) -> float:
    for key in ("acc_norm,none", "acc,none", "acc_norm", "acc"):
        if key in task_res and task_res[key] is not None:
            return float(task_res[key]) * 100.0
    raise KeyError(f"No accuracy metric found in task result keys: {list(task_res.keys())}")


def run_lm_eval_for_ckpt(
    name: str,
    model_path: str,
    tokenizer_name: str,
    tasks: List[str],
    out_dir: Path,
    batch_size: str,
    num_fewshot: int,
    device: str,
    dtype: str,
) -> Dict[str, float]:
    ckpt_out = out_dir / name
    ckpt_out.mkdir(parents=True, exist_ok=True)
    model_args = f"pretrained={model_path},dtype={dtype}"
    # train_llama_phase2.py saves weights via raw.save_pretrained(hf_ckpt) without tokenizer files.
    if tokenizer_name and not (Path(model_path) / "tokenizer_config.json").exists():
        model_args += f",tokenizer={tokenizer_name}"
    cmd = [
        sys.executable, "-m", "lm_eval",
        "--model", "hf",
        "--model_args", model_args,
        "--tasks", ",".join(tasks),
        "--num_fewshot", str(num_fewshot),
        "--batch_size", str(batch_size),
        "--device", device,
        "--output_path", str(ckpt_out),
    ]
    print(f"\n[lm_eval] Running {name} ({model_path}) on {len(tasks)} tasks...", flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True)

    # Locate lm-eval output json
    json_files = sorted(ckpt_out.rglob("results_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not json_files:
        json_files = sorted(ckpt_out.rglob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not json_files:
        raise FileNotFoundError(f"No lm_eval JSON output found under {ckpt_out}")
    raw = json.load(open(json_files[0], "r", encoding="utf-8"))
    res_block = raw.get("results", raw)

    scores: Dict[str, float] = {}
    for t in tasks:
        if t in res_block:
            scores[t] = round(_pick_metric(res_block[t]), 2)
    scores["AVG"] = round(sum(scores.values()) / max(len(scores), 1), 2)
    scores["eval_sec"] = round(time.perf_counter() - t0, 1)
    print(f"  [DONE] {name}: AVG={scores['AVG']:.2f}% ({scores['eval_sec']:.1f}s) | {scores}", flush=True)
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="+", required=True, help="Pairs of LABEL=HF_MODEL_DIR")
    parser.add_argument("--tokenizer", type=str, default="TinyLlama/TinyLlama_v1.1", help="Fallback tokenizer if hf_ckpt lacks tokenizer files")
    parser.add_argument("--tasks", type=str, default=",".join(DEFAULT_TASKS))
    parser.add_argument("--num_fewshot", type=int, default=0)
    parser.add_argument("--batch_size", type=str, default="auto")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--out_dir", type=str, required=True)
    args = parser.parse_args()

    # Check lm_eval availability cleanly before launching
    try:
        import lm_eval  # noqa: F401
    except ImportError:
        print(
            "ERROR: `lm_eval` is not installed. Install it on the server with:\n"
            "  pip install lm-eval",
            file=sys.stderr,
        )
        sys.exit(1)

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Dict[str, float]] = {}
    for spec in args.checkpoints:
        if "=" not in spec:
            raise ValueError(f"Expected LABEL=PATH, got: {spec}")
        label, path = spec.split("=", 1)
        summary[label] = run_lm_eval_for_ckpt(
            label, path, args.tokenizer, tasks, out_dir, args.batch_size, args.num_fewshot, args.device, args.dtype
        )

    json.dump(summary, open(out_dir / "acl_downstream_summary.json", "w", encoding="utf-8"), indent=2)

    # Paper-ready Markdown table
    header = "| Method | " + " | ".join(tasks) + " | **Avg (%)** |"
    sep = "| :--- | " + " | ".join([":---:"] * len(tasks)) + " | :---: |"
    md_lines = [
        f"# ACL 2027 Downstream NLP Benchmark Results ({args.num_fewshot}-shot)\n",
        header,
        sep,
    ]
    for label, sc in summary.items():
        vals = " | ".join(f"{sc.get(t, float('nan')):.2f}" for t in tasks)
        md_lines.append(f"| `{label}` | {vals} | **{sc['AVG']:.2f}** |")
    (out_dir / "acl_downstream_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nSaved {out_dir / 'acl_downstream_summary.md'} & .json")


if __name__ == "__main__":
    main()
