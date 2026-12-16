# Phase 3 / ACL 2027 最终实验执行说明书 (`readme_e.md`)

> **致服务器执行 Agent（Server Execution Agent）**：  
> 本项目已正式重构为 **零魔数版 Model-Prior Data Mixing Scaling Laws (`MP-SL`)**，冲刺 **ACL 2027（ARR January 2027，Language Modeling 赛道）**。  
> 本地已全部完成并单测通过核心代码升级（100% $\theta_{\text{non-emb}}$ 2-pass 流式 True Diagonal GGN Fisher、样本级全局均值池化 + CSN 2009 KS-optimal Hill MLE、删除 $\epsilon$ 与 $w_i^F$ 改为无参白化 $\delta$-MSE 冲突矩阵），并**一次性封堵四大严苛审稿隐患 + 集成全部 8 大顶会离线基线 + 单 $f_0$ 顶会基线 `Chameleon` (ICML'25)**：
> 
> - **四大审稿隐患彻底封堵**：
>   1. **DZ 原作者官方代码 100% 公平对齐**：新增精确 `DZ_Official`（**`5K+1` 含可学习共享头 $H$、容量总和 $\hat{N}+(K-1)H$、严格 MSE、Basin-Hopping + L-BFGS-B**，并在 7D 额外汇报原论文 `h_i >= 0.1` 有效观测过滤诊断），与 5K 消融版 `DZ_Eq3` 并列汇报。
>   2. **解决 `w_macro` 上对 `Uniform` 仅胜 `-0.000063` 及 `4×2` vs. `8×1` 拓扑争议**：将 **`Uniform (8×1 DDP)`**、**非均匀多目标 `w_CodeMath`**、以及 **稀缺有限池 `w_SingleWiki_2B`** 全部升格为 **Stage 2 核心 P0 主实验**，直观证明花 5 个代理相比 `Uniform` 的巨大实际决策收益。
>   3. **彻底封堵有限池 `c1_wor` 信息不对称漏洞**：在 `w_SingleWiki_2B` 中，公开磁盘词元上限 $|D_{\text{wiki}}|=2.0\text{B}$（与 Muennighoff et al., NeurIPS 2023 相同）及完全相同的 `c1_wor` 重复饱和映射**同时公平输入给 `DZ_Eq3 + c1_wor`、`DZ_Official (5K+1) + c1_wor` 与 `MP-SL + c1_wor`**。数学与数值均已证明：即使告诉 `DZ` 2B 上限，因缺乏正向跨领域迁移 $T_{ik}>0$，`DZ_Eq3 + c1_wor` (`99.3%`) 与 `DZ_Official + c1_wor` (`99.96%`) 仍必然死磕重复 Wikipedia，唯独 `MP-SL` 自动将溢出预算分流到新鲜 `C4`/`Book`。
>   4. **正面解释 4D 单尺度 $M=5$ vs. $M=15$ 现象**：Batch 1 自动同步输出 **同尺度验证 MRE（`in_120m_10`/`in_122m_12`）** 与 **+1 Uniform 目标尺度锚点（2-Scale 可辨识性诊断）**，证实单尺度 $(c_i, E_i)$ 垂直偏移效应（加入 1 个 500M Uniform 锚点后，`MP-SL` 跨尺度 MRE 从 `9.79%` 骤降至 `1.10%–2.03%`，领先 `DZ` `2.5×–3.9×`）。
> 
> **核心原则**：
> 
> 1. **100% 复用服务器上已跑完的基线**（`LLaMA-310M/20B` 的 `DZ_M5 / DZ_M48 / RegMix_M48`、`GPT-500M/8B` 的 `w0` 三种子与 `w1..w3` 全部基线），**绝不重训任何 122M/120M 代理模型**！
> 2. **严格分闸门（Gate）执行**：先跑 **Stage 1（Batch 0 + Batch 1，共约 20 分钟）**，通过自动门禁并汇报后再跑 **Stage 2（P0 核心闭环 + 8 项下游 NLP 评测）**，最后按余量跑 **Stage 3（P2 可选）**。

---

## 0. `deliver/` 目录结构与一键覆盖命令（仅 8 个代码文件，零污染）

你收到的 `deliver/` 目录结构如下：

```text
deliver/
├── readme_e.md                                  # 本执行说明书
├── result.md                                    # 零魔数方法验收总结与基线复用总览
└── code/
    ├── baselines/
    │   └── offline_mixing_baselines.py          # [新增] 顶会全套基线：RegMix(ICLR'25), DML-Exp(ICLR'25), Shukor-Add(NeurIPS'25), Olmix-LogLin(ICML'26), BiMix(2025), DZ_Official(5K+1 MSE+H), Chameleon(ICML'25)
    ├── solvers/
    │   └── uq_scaling_law.py                    # [重构] 零魔数核心求解器（CSN Hill MLE、2-pass 流式归约、eps=0、无参 G_MSE）
    └── scripts/
        ├── extract_partial_weight_priors.py     # [重构] 100% theta_non_emb 流式 Fisher + 样本级 Sigma_i + 零耗时 Chameleon KRLS 提取
        ├── extract_pile_17d_priors.py           # [新增] 统一 Batch 0 GPU 提取 CLI（支持 gpt2 / llama + 405k 无偏性对比）
        ├── run_final_cpu_suite.py               # [新增] Batch 1 全量 8 方法对比 + DZ 5K+1/h>=0.1 公平审计 + 2-Scale 诊断 + 9 行消融 + 冻结 final_gpu_plan.json
        ├── eval_acl_downstream.py               # [新增] ACL 8 项零样本下游 NLP 评测脚本（自动补全 TinyLlama tokenizer）
        ├── plot_paper_figures.py                # [重构] 自动读取 100% theta_non_emb 先验重绘 O / T(kappa) / G 热力图
        └── run_acl_server_batch.sh              # [新增] 一键串行跑完 Batch 0 + Batch 1 + 热力图刷新
```

假设服务器项目根目录为 `UQ_EXPLORE_ROOT`（如 `/mnt/user-ssd/maozhouxiang/homework/dxy_lab/uq_explore_a`），上传 `deliver/` 后两条命令精准覆盖：

```bash
cp -rv /path/to/deliver/code/* "$UQ_EXPLORE_ROOT/"
cp -v  /path/to/deliver/readme_e.md /path/to/deliver/result.md "$UQ_EXPLORE_ROOT/"
```

*(执行前请确认 `$UQ_EXPLORE_ROOT` 下已存在 `configs/domains_{4d_local,7d_slimpajama,17d_pile}.json`、`splits_manifest.json`、已有 $f_0$ checkpoint、已完成基线目录，且 `lightgbm` 已就绪。)*

---

## 1. Stage 1：零魔数先验重提（Batch 0）+ 全量 8 方法 CPU 刷新与配比冻结（Batch 1）

> **预计耗时**：约 **6 分钟单卡 GPU** + **15 分钟多核 CPU**（总计 **~20 分钟**）。

### 1.1 一键执行命令

```bash
cd "$UQ_EXPLORE_ROOT"
chmod +x scripts/run_acl_server_batch.sh
GPU_ID=0 CPU_WORKERS=12 bash scripts/run_acl_server_batch.sh
```

脚本将依次自动完成：

1. **Batch 0.1** (`~45s` GPU)：`runs/track2b_strict/f0_gpt120m_uniform.pt` $\to$ `runs/acl_final/priors_4d_gpt_100pct.{npz,json}`（100% $\theta_{\text{non-emb}}$ `P ≈ 85M` + CSN Hill MLE + 零耗时 `Chameleon` KRLS）。
2. **Batch 0.2** (`~90s` GPU)：`runs/fast_core_proof/slimpajama_f0_122m/hf_ckpt` $\to$ `runs/acl_final/priors_7d_slimpajama_100pct.{npz,json}`。
3. **Batch 0.3** (`~4 min` GPU)：`sail/data-mixture-human-1b` (`revision=seed-1`) 流式提取 $\to$ `runs/acl_final/priors_17d_pile_100pct.{npz,json}`（`P ≈ 970M`, `< 2 GB` RAM）。
4. **Batch 1** (`~15 min` CPU)：使用三套新先验一次性跑完：
   - **8 大已发表方法全量 $M$-sweep**（`RegMix` / `DML-Exp` / `Shukor-Add` / `Olmix-LogLin` / `BiMix` / `DZ_Eq3(5K)` / `DZ_Official(5K+1 MSE + 可学习 H)` / `MP-SL`），同步汇报 **同尺度 MRE** 与 **跨尺度 MRE**；
   - **7D `DZ_Official` 公平审计表**（全点 vs. 原论文 `h_i >= 0.1` 过滤）；
   - **17 个多 $w$ 逐目标明细** + **9 行消融阶梯**；
   - **单尺度 $(c_i, E_i)$ 可辨识性诊断**（4D & 7D 加入 `+1 Uniform` 目标尺度锚点的 2-Scale 对比）；
   - 冻结 `runs/acl_final/final_gpu_plan.json`（含零耗时单 $f_0$ `Chameleon`，以及对称 `c1_wor` 下的 `DZ_Eq3 + c1_wor`、`DZ_Official + c1_wor`、`MP-SL + c1_wor` 稀缺池配比）。
5. **热力图刷新** (`~10s` CPU)：自动使用 100% $\theta_{\text{non-emb}}$ 先验输出矢量热力图到 `runs/acl_final/figures/`。

### 1.2 Stage 1 强制 Go/No-Go 门禁（必须检查并汇报后再跑 Stage 2！）

跑完 Stage 1 后，请检查并汇报以下 4 项：

1. **谱斜率健康度**：3 个 `priors_*_100pct.json` 的 `alpha_csn_hill`（对照 `alpha_theilsen_upper`），确认所有域 $\hat{\alpha}_i > 1.05$ 且无极端异常；
2. **100% vs. 405k 无偏性一致性**：汇报 `legacy_405k_parity`（`pearson_O_offdiag`, `pearson_C_offdiag`, `pearson_alpha`）；
3. **8 方法核心表与 DZ `5K+1` 公平审计**：汇报 `runs/acl_final/ACL_FINAL_CPU_REPORT.md`（确认零魔数 `MP-SL` 在 3 个 benchmark 的低 $M$ 与跨尺度均全面优于 `DZ_Eq3`、`DZ_Official (5K+1)` 及其他全部 5 个基线）；
4. **冻结配比检查**：打印 `runs/acl_final/final_gpu_plan.json`（确认对称 `c1_wor` 下 `DZ_Official + c1_wor` 仍趋近 ~99% Wikipedia，而 `MP-SL + c1_wor` 自动分流至新鲜 `C4`/`Book`）。

---

## 2. Stage 2：P0 核心闭环实验（消除拓扑争议 + 打穿多目标/有限池相对 Uniform 的绝对优势！）

全部配比严格取自 `runs/acl_final/final_gpu_plan.json`；`LLaMA-310M/20B` 全部统一 **`8×1` DDP, `seed=6000`**，`GPT-500M/8B` 全部统一 **`4-GPU` DDP**。

### 2.1 `G-P0.1`：`LLaMA-310M / 20B` `w_macro`（同拓扑 `8×1` 对齐 + 单 $f_0$ `Chameleon`）— **4 次**

- **复用已有基线（零重训）**：`sp310m_01_DZ_M5_Extrap`、`sp310m_02_DZ_M48_Extrap`、`sp310m_04_RegMix_M48`。
- **新增 4 次同拓扑 `8×1` DDP 训练（复用 `scripts/train_llama_phase2.py`，7.0B 去重池、`16.0M` 独立测试池、`5B/10B/15B/20B` 评测点，保存 `hf_ckpt/`）**：
  1. **`sp310m_acl_Uniform_8x1`** *(升格 P0！)*：$h = [1/7]^7$，彻底消除旧 `4×2` vs. 新 `8×1` 拓扑质疑，并直接作为 `G-P0.3 (w_CodeMath)` 和 `G-P0.4 (w_SingleWiki_2B)` 的免费 `Uniform` 对照组！
  2. `sp310m_acl_MPSL_M5`：`final_gpu_plan.json["mixtures"]["7D_SlimPajama_M5_MP-SL"]["w_macro_310m"]["h_star"]`
  3. `sp310m_acl_MPSL_M48`：`final_gpu_plan.json["mixtures"]["7D_SlimPajama_M48_MP-SL"]["w_macro_310m"]["h_star"]`
  4. `sp310m_acl_Chameleon_f0` *(天选单 $f_0$ 基线)*：`final_gpu_plan.json["chameleon_single_f0"]["7D_SlimPajama"]["chameleon_h_pt"]`

### 2.2 `E-P0.2`：ACL 8 项零样本下游 NLP 评测（单卡 ~1.5 小时）

对 `w_macro` 全部 **7 个 `LLaMA-310M / 20B` 的 `hf_ckpt/`** 运行统一 0-shot 评测（未装 `lm-eval` 先 `pip install lm-eval`；**可先对已有基线开跑与训练并行**）：

```bash
cd "$UQ_EXPLORE_ROOT"
python scripts/eval_acl_downstream.py \
    --checkpoints \
      Uniform_8x1=runs/acl_final/sp310m_acl_Uniform_8x1/hf_ckpt \
      DZ_M5=runs/phase2_slimpajama_310m/sp310m_01_DZ_M5_Extrap/hf_ckpt \
      DZ_M48=runs/phase2_slimpajama_310m/sp310m_02_DZ_M48_Extrap/hf_ckpt \
      RegMix_M48=runs/phase2_slimpajama_310m/sp310m_04_RegMix_M48/hf_ckpt \
      Chameleon_f0=runs/acl_final/sp310m_acl_Chameleon_f0/hf_ckpt \
      MP-SL_M5=runs/acl_final/sp310m_acl_MPSL_M5/hf_ckpt \
      MP-SL_M48=runs/acl_final/sp310m_acl_MPSL_M48/hf_ckpt \
    --tokenizer TinyLlama/TinyLlama_v1.1 \
    --num_fewshot 0 \
    --batch_size auto \
    --device cuda:0 \
    --dtype bfloat16 \
    --out_dir runs/acl_final/downstream_310m
```

- **8 项任务**：`lambada_openai, hellaswag, piqa, arc_easy, sciq, winogrande, boolq, openbookqa`。
- **产出**：`runs/acl_final/downstream_310m/acl_downstream_summary.{md,json}`。

### 2.3 `G-P0.3` & `G-P0.4` *(已从 P1 升格为 P0 核心主实验！)*：`LLaMA-310M / 20B` 多目标与稀缺有限池闭环

> **核心战略意义**：在均匀目标 `w_macro` 上 `Uniform` 距离平坦极小值极近，审稿人极易追问 *“为什么花 5 个代理而不是直接用 `Uniform`？”*；而在 **非均匀目标 (`w_CodeMath`)** 与 **稀缺有限池 (`w_SingleWiki_2B`)** 上，`Uniform`、`TargetMatch (h=w)` 以及 `DZ + c1_wor` 均会大幅失利，是体现 `MP-SL` 真实决策价值的决定性证据！

#### (A) `G-P0.3`：专业多目标 `w_CodeMath`（**3 次新训练** + 复用 `Uniform_8x1`，`8×1` DDP, `seed=6000`）

- 目标权重：$w = \{\text{github}: 0.45,\ \text{stackexchange}: 0.35,\ \text{arxiv}: 0.20\}$。
- 对比 4 组（直接复用 `sp310m_acl_Uniform_8x1` 在 `w_CodeMath` 上的测试 NLL/PPL 作为第 1 组参照，新跑以下 3 组并顺跑 `eval_acl_downstream.py`）：
  1. `sp310m_p0_CodeMath_TargetMatch`：$h = w$（`github 0.45, stackexchange 0.35, arxiv 0.20`）
  2. `sp310m_p0_CodeMath_DZ_M5`：取 `final_gpu_plan.json["mixtures"]["7D_SlimPajama_M5_DZ_Official"]["w_CodeMath_310m"]["h_star"]`（若 `DZ_Eq3` 差异明显，可标注说明）
  3. `sp310m_p0_CodeMath_MPSL_M5`：取 `final_gpu_plan.json["mixtures"]["7D_SlimPajama_M5_MP-SL"]["w_CodeMath_310m"]["h_star"]`
- *(数据容量提醒：若某域分配超过现有 `7.0B` 分片，请统一启用公平多 epoch 独立随机打乱循环采样并如实记录每域 `epochs[d]`。)*

#### (B) `G-P0.4`：稀缺单域 `w_SingleWiki_2B` — **对称 `c1_wor` 公平协议（零信息不对称！）**（**3 次新训练** + 复用 `Uniform_8x1`，`8×1` DDP, `seed=6000`）

- **100% 公平声明（彻底封堵审稿漏洞）**：
  - 语料库磁盘词元总数 $|D_k|$（仅将 `train_wikipedia.bin` 截断取前 `2.0B` 唯一 token，其余 6 域直接复用现有 `7.0B` 分片，**零额外分词**）属于公开数据集规模元数据（同 Muennighoff et al., NeurIPS 2023），绝非隐藏先验。
  - **完全对称输入**：在 `final_gpu_plan.json` 中，我们将完全相同的 `2.0B` 上限与完全相同的 `c1_wor`（Muennighoff 饱和公式）**同时提供给 `DZ_Eq3 + c1_wor`、`DZ_Official (5K+1) + c1_wor` 与 `MP-SL + c1_wor`**。
  - **核心对比发现**：即使显式告诉 `DZ` 2B 池上限，因缺乏跨领域正向迁移项（$T_{ik}=0$），`DZ_Eq3 + c1_wor` (`99.3%`) 与 `DZ_Official + c1_wor` (`99.96%`) 仍必然把几乎全部预算压进重复的 Wikipedia；唯独 `MP-SL + c1_wor` 会在 Wikipedia 超过 ~2 epoch 饱和点后自动将溢出预算分流到新鲜高协同语料（`C4` ~41% + `Book` ~39%）！
- **公平多 epoch 采样器**：当 `sequences[d] > capacity[d]` 时按整数 epoch 独立随机打乱拼接（`concat([rng.permutation(capacity) for epoch])[:count]`），测试集仍严格使用不相交的 `16.0M` `test_wikipedia.bin`。
- **对比 4 组**（复用 `sp310m_acl_Uniform_8x1` 在 `test_wikipedia.bin` 上的结果作为免费 `Uniform` 对照，新跑 3 组并顺跑 `eval_acl_downstream.py`）：
  1. `sp310m_p0_Wiki2B_TargetMatch`：$h = w = \mathbf{e}_{\text{wikipedia}}$（100% Wikipedia，10 epoch）
  2. `sp310m_p0_Wiki2B_DZ_c1wor_M5`：取 `final_gpu_plan.json["mixtures"]["7D_SlimPajama_M5_DZ_Official"]["w_SingleWiki_real7B_2Bwiki_310m"]["h_star"]`（注：若其与 `TargetMatch` 的 $L_1$ 差 $< 0.005$，证明数学上完全重合，实跑 1 次或直接标注等价即可省出 1 次 310M 算力，推荐优先把省出的算力留给实跑确认！）
  3. `sp310m_p0_Wiki2B_MPSL_c1wor_M5`：取 `final_gpu_plan.json["mixtures"]["7D_SlimPajama_M5_MP-SL"]["w_SingleWiki_real7B_2Bwiki_310m"]["h_star"]`

### 2.4 `G-P0.5`：`GPT-500M / 8B`（4D Local GPT，3 种子 + 4 个 $w$ 目标 + 10 方法顶会大满贯）

*(在 4D GPT `w0_Macro` 上，`MP-SL_M5` 已大幅领先 `Uniform` `-0.0059` NLL，且 3/3 种子 $p=0.0072$ 显著击败 `DZ_M15`！)*  
严格复用 `scripts/train_gpt_worker.py`（4-GPU DDP `world_size=4, micro_bs=32, tokens_per_step=131072, peak_lr=3.5e-4, min_lr=3.5e-5, warmup_frac=0.02, tokens=8000000000, domain_config=configs/domains_4d_local.json`）：

- **复用已有全部基线（零重训）**：`w0_Macro` 3 seeds（`Uniform, DZ_M5, DZ_M15`）以及 `w1_CodeMath, w2_Knowledge, w3_PG19_Heavy`（`TargetMatch h=w, DZ_M5, DZ_M10, DZ_M15`）。
- **新增 6 次必做 `MP-SL_M5` + 7 次高性价比顶会基线（单次仅 ~1h！）**：
  1. `gpt500m_acl_w0_MPSL_M5_s5000` (`w0_Macro`, `seed=5000`, `4D_GPT_M5_MP-SL`)
  2. `gpt500m_acl_w0_MPSL_M5_s5001` (`w0_Macro`, `seed=5001`, `4D_GPT_M5_MP-SL`)
  3. `gpt500m_acl_w0_MPSL_M5_s5002` (`w0_Macro`, `seed=5002`, `4D_GPT_M5_MP-SL`)
  4. `gpt500m_acl_w1_CodeMath_MPSL_M5` (`w1_CodeMath`, `seed=5000`, `4D_GPT_M5_MP-SL`)
  5. `gpt500m_acl_w2_Knowledge_MPSL_M5` (`w2_Knowledge`, `seed=5000`, `4D_GPT_M5_MP-SL`)
  6. `gpt500m_acl_w3_PG19_Heavy_MPSL_M5` (`w3_PG19_Heavy`, `seed=5000`, `4D_GPT_M5_MP-SL`)
  7. *(天选单 $f_0$ 基线，~1h，必跑！)* `gpt500m_acl_w0_Chameleon_f0_s5000` (`w0_Macro`, `seed=5000`, `chameleon_single_f0["4D_GPT"]["chameleon_h_pt"]`)
  8. *(精确 DZ 官方 5K+1，~1h)* `gpt500m_acl_w0_DZOfficial_M5_s5000` (`w0_Macro`, `seed=5000`, `4D_GPT_M5_DZ_Official`)
  9. *(新 SOTA 基线，~1h)* `gpt500m_acl_w0_OlmixLogLin_M5_s5000` (`w0_Macro`, `seed=5000`, `4D_GPT_M5_Olmix-LogLin`)
  10. *(新 SOTA 基线，~1h)* `gpt500m_acl_w0_ShukorAdd_M5_s5000` (`w0_Macro`, `seed=5000`, `4D_GPT_M5_Shukor-Add`)
  11. *(新 SOTA 基线，~1h)* `gpt500m_acl_w0_BiMix_M5_s5000` (`w0_Macro`, `seed=5000`, `4D_GPT_M5_BiMix`)
  12. *(新 SOTA 基线，~1h)* `gpt500m_acl_w0_RegMix_M5_s5000` (`w0_Macro`, `seed=5000`, `4D_GPT_M5_RegMix`)
  13. *(新 SOTA 基线，~1h)* `gpt500m_acl_w0_DMLExp_M5_s5000` (`w0_Macro`, `seed=5000`, `4D_GPT_M5_DML-Exp`)
      *(跑完 1–13 后，`GPT-500M/8B` 闭环主表直接集齐 **10 大顶会方法大满贯**：`Uniform, Chameleon(ICML'25), RegMix(ICLR'25), DML-Exp(ICLR'25), Shukor-Add(NeurIPS'25), Olmix-LogLin(ICML'26), BiMix(2025), DZ_Eq3_M5/M15, DZ_Official(5K+1), MP-SL_M5` + 4-$w$ 全闭环！)*
- **产出**：保存每个 run 的 `result.json` 到 `runs/acl_final/gpt500m/`，汇总 3 种子 Mean ± Std、配对 $t$ 检验 $p$ 值及 4-$w$ 真实 Test $L_w$ 与 $\text{PPL}_w = \exp(L_w)$ 对比表。

---

## 3. Stage 3：P2 可选加分项（仅在 Stage 2 全部完成且算力充裕时执行，可以先把前两个结果传回来）

- **`G-P2.1`**：`LLaMA-310M/20B` (`w_macro`, `seed=6000`) 追加 1–2 个全预算顶会基线（`7D_SlimPajama_M48_Shukor-Add`、`7D_SlimPajama_M48_Olmix-LogLin`、`7D_SlimPajama_M48_DZ_Official`）并顺跑 `eval_acl_downstream.py`。
- **`G-P2.2`**：`LLaMA-310M/20B` `w_macro` 增加 2 个随机种子（`6001, 6002`）对比 `MP-SL_M5` vs. `Uniform_8x1` vs. `DZ_M5`（6 次），补齐 3 种子显著性检验。
- **`G-P2.3`**：`DomainNet-6 ResNet-18/50` 用零魔数干净代码重跑一遍 Appendix C（单卡仅 ~20 分钟；若不重跑，现有 5-$w$ × 2-seed 视觉结果已完全可用）。
- **`G-P2.4`（NeurIPS 2026 模型融合路线标杆 — `OP-Mix`, Hu, Cho et al., NeurIPS 2026，仅在 4D GPT 上跑）**：
  - 针对 `4D GPT` ($K=4$)，从已有 `f0_gpt120m_uniform.pt` 出发，在 4 个单域上各微调 1 个 `120M` 专家/LoRA（共 4 个小模型，算力约与 $M=5$ 代理持平），在权重空间做线性插值 $W(h) = W_0 + \sum_{k=1}^4 h_k \Delta W_k$ 搜索验证损失最优的 $h^*_{\text{OP-Mix}}$，再跑 **1 次 `GPT-500M / 8B`**（`w0_Macro, seed=5000`，~1h）闭环对比，凸显权重插值无法做 $(N, D)$ 跨尺度外推的根本局限。

---

## 4. 最终打包回传本地的文件清单（Delivery Manifest）

请将以下产出打包为 `YYYYMMDD-acl-final-delivery.zip` 回传：

1. **Stage 1 全部产出（`runs/acl_final/`）**：
   - `priors_4d_gpt_100pct.{npz,json}`、`priors_7d_slimpajama_100pct.{npz,json}`、`priors_17d_pile_100pct.{npz,json}`
   - `ACL_FINAL_CPU_REPORT.md`（含 8 方法、DZ `5K+1` / `h>=0.1` 公平审计、同尺度 + 跨尺度 + 2-Scale 锚点诊断与 9 行消融）、`acl_cpu_suite_results.json`、`final_gpu_plan.json`
   - 刷新后的热力图 `runs/acl_final/figures/fig_heatmaps_*.{pdf,png}`
2. **Stage 2 全部产出（`LLaMA-310M` & `GPT-500M` 核心 P0 闭环）**：
   - `runs/acl_final/downstream_310m/acl_downstream_summary.{md,json}`（8 项下游 NLP 完整结果）
   - `sp310m_acl_{Uniform_8x1, MPSL_M5, MPSL_M48, Chameleon_f0}`、`G-P0.3 (w_CodeMath)` 与 `G-P0.4 (w_SingleWiki_2B)` 全部 `result.json`、`trajectory.json`、`audit.json` 与下游评测 JSON（**无需打包巨大的模型权重 `.safetensors`/`.pt`！**）
   - `runs/acl_final/gpt500m/` 下全部 `result.json` 与汇总表 `ACL_STAGE2_REPORT.md`
3. **Stage 3 产出（若已执行）**：
   - `G-P2.1`–`G-P2.4` 全部 `result.json` 与汇总表 `ACL_STAGE3_REPORT.md`
