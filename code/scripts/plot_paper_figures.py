"""
Publication-Ready Heatmaps of Model Priors: O (Overlap), S / T(kappa) (Synergy), and G_kk = 2(1 - C) (Conflict).
Saves clean PDF + 300-DPI PNG figures into `paper/figures/`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_ROOT.parent
PAPER_RESULTS = REPO_ROOT / "paper" / "results"
OUT_DIR = (REPO_ROOT / "paper" / "figures") if (REPO_ROOT / "paper").exists() else (CODE_ROOT / "runs" / "acl_final" / "figures")

if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from solvers.uq_scaling_law import build_mse_conflict_from_OS, load_priors_npz


def _short_label(name: str) -> str:
    mapping = {
        "commoncrawl": "CommonCrawl",
        "stackexchange": "StackExch",
        "wikipedia": "Wikipedia",
        "github": "GitHub",
        "arxiv": "ArXiv",
        "book": "Book",
        "c4": "C4",
        "pile_cc": "Pile-CC",
        "pubmed_central": "PubMed-C",
        "pubmed_abstracts": "PubMed-A",
        "uspto_backgrounds": "USPTO",
        "nih_exporter": "NIH-Exp",
        "hackernews": "HackerNews",
        "philpapers": "PhilPapers",
        "enron_emails": "Enron",
        "bookcorpus2": "BookC2",
        "gutenberg": "Gutenberg",
        "gutenberg_pg_19": "Gutenberg",
        "wikipedia_en": "Wikipedia",
        "freelaw": "FreeLaw",
        "europarl": "EuroParl",
        "ubuntu_irc": "UbuntuIRC",
        "dm_mathematics": "DM-Math",
        "books3": "Books3",
        "openwebtext2": "OWT2",
    }
    return mapping.get(name.lower(), name)


def plot_three_matrix_heatmap(
    domain_names: List[str],
    O_mat: np.ndarray,
    S_mat: np.ndarray,
    C_mat: np.ndarray,
    title: str,
    out_stem: Path,
    kappa: Optional[float] = None,
    annotate: bool = True,
) -> None:
    K = len(domain_names)
    labels = [_short_label(n) for n in domain_names]
    O = np.asarray(O_mat, dtype=np.float64)
    S = np.asarray(S_mat, dtype=np.float64)
    C = np.asarray(C_mat, dtype=np.float64)

    # Bounded transfer matrix T(kappa) if kappa is given, else Synergy S
    if kappa is not None:
        M_syn = kappa * S.copy()
        np.fill_diagonal(M_syn, 1.0)
        syn_title = rf"Transfer Matrix $T(\kappa)$ ($\kappa={kappa:.2f}$)"
    else:
        M_syn = S.copy()
        np.fill_diagonal(M_syn, 1.0)
        syn_title = r"Synergy Prior $S_{ik} = O_{ik}\max(0, C_{ik})$"

    # Parameter-free pairwise Fisher-Rao chord conflict: G^(i)_{kk} = 2(1 - C_{ik}) in [0, 4]
    G_pair = 2.0 * (1.0 - C)
    np.fill_diagonal(G_pair, 0.0)

    off = ~np.eye(K, dtype=bool)
    o_vmin = max(0.0, float(np.floor(np.min(O[off]) * 20.0) / 20.0))
    o_vmax = 1.0

    # For T(kappa), scale colorbar cleanly to off-diagonal range if kappa < 0.95 so structure pops
    if kappa is not None:
        s_vmin = max(0.0, float(np.floor(np.min(M_syn[off]) * 20.0) / 20.0))
        s_vmax = min(1.0, float(np.ceil(np.max(M_syn[off]) * 20.0) / 20.0) + 0.05)
    else:
        s_vmin = max(0.0, float(np.floor(np.min(M_syn[off]) * 20.0) / 20.0))
        s_vmax = 1.0

    g_vmin = 0.0
    g_vmax = float(np.ceil(np.max(G_pair[off]) * 10.0) / 10.0)

    figsize = (15.2, 4.6) if K <= 8 else (18.5, 6.2)
    fig, axes = plt.subplots(1, 3, figsize=figsize, constrained_layout=True)

    panels: List[Tuple[np.ndarray, str, str, float, float]] = [
        (O, r"Fisher Curvature Overlap $O_{ik}$", "Blues", o_vmin, o_vmax),
        (M_syn, syn_title, "YlGn", s_vmin, s_vmax),
        (G_pair, r"Pairwise Conflict $G^{(i)}_{kk} = 2(1 - C_{ik})$", "OrRd", g_vmin, g_vmax),
    ]

    tick_fs = 9.5 if K <= 8 else 7.5
    val_fs = 8.2 if K <= 8 else 5.8

    for ax, (mat, ptitle, cmap, vmin, vmax) in zip(axes, panels):
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal")
        ax.set_title(ptitle, fontsize=11.5, fontweight="bold", pad=8)
        ax.set_xticks(range(K))
        ax.set_yticks(range(K))
        ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=tick_fs)
        ax.set_yticklabels(labels, fontsize=tick_fs)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.ax.tick_params(labelsize=8.5)

        if annotate and K <= 8:
            mid = 0.5 * (vmin + vmax)
            for r in range(K):
                for c in range(K):
                    v = mat[r, c]
                    txt_color = "white" if v > mid + 0.18 * (vmax - vmin) else "#111111"
                    ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=val_fs, color=txt_color)

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=1.03)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{out_stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out_stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_stem}.png & .pdf")


def _resolve_prior(preferred: Path, fallback: Path) -> Tuple[Path, str]:
    if Path(f"{preferred}.npz").exists():
        return preferred, "100% non-emb"
    return fallback, "405k legacy"


def main() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
    })

    # Optional dynamic kappa lookup from Batch 1 CPU suite output if present
    kappa_7d, kappa_4d = 0.478, 0.099
    plan_path = CODE_ROOT / "runs" / "acl_final" / "final_gpu_plan.json"
    if plan_path.exists():
        try:
            plan = json.load(open(plan_path, encoding="utf-8"))
            kappa_7d = float(plan["mixtures"]["7D_SlimPajama_M5_MP-SL"]["kappa"])
            kappa_4d = float(plan["mixtures"]["4D_GPT_M5_MP-SL"]["kappa"])
        except Exception:
            pass

    # 1. DomainNet-6 (Vision — optional on LLM-only GPU server)
    vision_json = PAPER_RESULTS / "vision_domainnet6" / "vision_priors.json"
    if vision_json.exists():
        vp = json.load(open(vision_json, encoding="utf-8"))
        O6 = np.asarray(vp["O_mat"], dtype=np.float64)
        S6 = np.asarray(vp["S_mat"], dtype=np.float64)
        C6, _ = build_mse_conflict_from_OS(O6, S6)
        plot_three_matrix_heatmap(
            vp["domain_names"], O6, S6, C6,
            title="DomainNet-6 (Vision, ResNet-18): Model-Prior Structure (O, S, and Parameter-Free Conflict)",
            out_stem=OUT_DIR / "fig_heatmaps_domainnet6",
            kappa=None,
            annotate=True,
        )
    else:
        print(f"[INFO] Skipping Vision heatmap ({vision_json} not present on this host).")

    # 2. 7D SlimPajama (LLaMA-122M, auto-prefers Batch 0 100% non-emb priors)
    p7_dir, p7_tag = _resolve_prior(
        CODE_ROOT / "runs" / "acl_final" / "priors_7d_slimpajama_100pct",
        CODE_ROOT / "runs" / "fast_core_proof" / "priors_7d_slimpajama_f0",
    )
    p7 = load_priors_npz(p7_dir, alpha_min=1.05, use_raw_alpha=True)
    plot_three_matrix_heatmap(
        p7.domain_names, p7.O_mat, p7.S_mat, p7.C_mat,
        title=f"7-Domain SlimPajama (LLaMA-122M, {p7_tag}): Overlap O, Transfer T(kappa), and Pairwise Conflict",
        out_stem=OUT_DIR / "fig_heatmaps_slimpajama7",
        kappa=kappa_7d,
        annotate=True,
    )

    # 3. 4D Local GPT (GPT-120M)
    p4_dir, p4_tag = _resolve_prior(
        CODE_ROOT / "runs" / "acl_final" / "priors_4d_gpt_100pct",
        CODE_ROOT / "runs" / "fast_core_proof" / "priors_4d_local",
    )
    p4 = load_priors_npz(p4_dir, alpha_min=1.05, use_raw_alpha=True)
    plot_three_matrix_heatmap(
        p4.domain_names, p4.O_mat, p4.S_mat, p4.C_mat,
        title=f"4-Domain Local GPT (GPT-120M, {p4_tag}): Overlap O, Transfer T(kappa), and Pairwise Conflict",
        out_stem=OUT_DIR / "fig_heatmaps_gpt4d",
        kappa=kappa_4d,
        annotate=True,
    )

    # 4. 17D Pile (1B / 1M val tokens) — reorder by semantic family so block structure pops!
    p17_dir, p17_tag = _resolve_prior(
        CODE_ROOT / "runs" / "acl_final" / "priors_17d_pile_100pct",
        CODE_ROOT / "runs" / "fast_core_proof" / "priors_17d_pile_human1b_1m",
    )
    p17 = load_priors_npz(p17_dir, alpha_min=1.05, use_raw_alpha=True)
    order_pref = [
        "github", "stackexchange", "dm_mathematics", "ubuntu_irc",
        "arxiv", "pubmed_central", "pubmed_abstracts", "philpapers", "nih_exporter", "uspto_backgrounds", "freelaw",
        "books3", "bookcorpus2", "gutenberg", "gutenberg_pg_19",
        "pile_cc", "openwebtext2", "wikipedia_en", "hackernews", "europarl", "enron_emails",
    ]
    idx17 = [p17.domain_names.index(n) for n in order_pref if n in p17.domain_names]
    for i in range(p17.K):
        if i not in idx17:
            idx17.append(i)
    names17 = [p17.domain_names[i] for i in idx17]
    O17 = p17.O_mat[np.ix_(idx17, idx17)]
    S17 = p17.S_mat[np.ix_(idx17, idx17)]
    C17 = p17.C_mat[np.ix_(idx17, idx17)]
    plot_three_matrix_heatmap(
        names17, O17, S17, C17,
        title="17-Domain The Pile (1B Reference f0): Overlap O, Synergy S, and Pairwise Conflict (Grouped by Family)",
        out_stem=OUT_DIR / "fig_heatmaps_pile17",
        kappa=None,
        annotate=False,
    )


if __name__ == "__main__":
    main()
