# ACL 2027 最终确认性实验执行说明书 (`readme_e.md`)

> **致服务器执行 Agent（Server Execution Agent）**：  
> 本次交付为 **ACL 2027 最终冻结版（Frozen Confirmatory Batch）**。模型公式、全部先验口径、基线实现与目标配比均已彻底锁定在 [`run_manifest.json`](run_manifest.json) 中：
> 
> - **唯一统一公式（`MP-SL`, $3K+2$ 拟合参数，零 Taylor 近似、零人为上限）**：
>   $$\hat{L}_i(h \mid N, D) = c_i \left(\frac{x_i^*(h, N)}{1 + \gamma Q_i(h)}\right)^{-b_i} + A_i \left(\hat{D}\sum_{k=1}^K T_{ik}(\kappa)\, h_k\right)^{-a_i} + E_i, \quad \kappa \in [0, 1],\; \gamma \ge 0.$$
> - **100% 规范化基线原则（严禁任何旧版 `DZ_Eq3` 冒充 `DZ-Official`）**：
>   - 全部 `DZ` 对照均采用原作者规范实现 **`DZ-Official`**（$5K+1$ 参数、可学习共享头 $H \ge 0$、MSE、Basin-Hopping + L-BFGS-B）。
>   - 历史 `LLaMA-310M` 与 `GPT-500M` 的旧 `DZ` 闭环均为 `DZ_Eq3`（或 `4×2` DDP），**一律不作为 `DZ-Official` 复用**；本批次全部按同协议重新规范补齐。
>   - **唯一允许复用的 5 条历史闭环**（经逐项核验同拓扑/同种子/同配比）：`LLaMA-310M RegMix_M48 (8×1, seed 6000 = 2.11052)`、`GPT-500M w0_Macro Uniform (seed 5000 = 2.0385)`、以及 `GPT-500M` 三个偏斜目标的 `TargetMatch (h=w)`（`1.5661 / 2.3504 / 2.3478`）。
>   - `GPT-500M` 新增多参数 SOTA 基线（`Shukor-Add`, `RegMix`）**一律使用严格过定的完整代理预算 `M=15`**；**不跑任何欠定预算的 GPU 闭环**。
> - **确认性实验工程门禁（无选择偏差）**：
>   - **仅允许因工程错误暂停**：`NaN / Inf`、域顺序错位、数据泄漏、采样器未满足配比/池约束、checkpoint 损坏。
>   - **严禁因指标排名暂停或回改公式**：无论某项子实验 `MP-SL` 领先还是落后，均完整保存日志、测试 NLL/PPL 与下游分数，**正负结果全部如实回传**。

---

## 0. `deliver/` 目录结构与部署命令

```text
deliver/
├── readme_e.md                                  # 本确认性执行说明书
├── result.md                                    # 论文离线结果与 GPU 槽位总对照表
├── run_manifest.json                            # 机读冻结清单（全部配比、种子、DDP、数据池、重复轮数与 GPU-h）
└── code/
    ├── solvers/
    │   └── uq_scaling_law.py                    # [冻结] 精确有效容量冲突求解器 + 解析梯度（已通过 1e-10 差分验证）
    ├── baselines/
    │   └── offline_mixing_baselines.py          # [冻结] 规范顶会基线（DZ-Official 5K+1, Shukor-Add, RegMix, Olmix, DML-Exp, BiMix, Chameleon）
    └── scripts/
        ├── audit_token_level_spectrum.py        # [新增 G0] 2 分钟 GPU 零窗口 token-level 协方差谱审计
        ├── check_g0_token_level.py              # [新增 G0] 10 秒 CPU 对比 token_level vs segments64
        ├── run_final_cpu_suite.py               # [更新] 精确有效容量 + 有限池 c1_wor 求解器
        ├── eval_acl_downstream.py               # ACL 8 项零样本下游 NLP 评测脚本
        ├── extract_partial_weight_priors.py     # 100% theta_non_emb 先验提取
        ├── extract_pile_17d_priors.py           # 1B 流式提取 CLI
        ├── plot_paper_figures.py                # 热力图绘图
        └── run_acl_server_batch.sh              # 参考批处理脚本
```

假设服务器项目根目录为 `UQ_EXPLORE_ROOT`（如 `/mnt/user-ssd/maozhouxiang/homework/dxy_lab/uq_explore_a`），覆盖部署并做 2 秒自检：

```bash
cp -rv /path/to/deliver/code/* "$UQ_EXPLORE_ROOT/"
cp -v  /path/to/deliver/readme_e.md /path/to/deliver/result.md /path/to/deliver/run_manifest.json "$UQ_EXPLORE_ROOT/"
cd "$UQ_EXPLORE_ROOT"
python -c "from solvers.uq_scaling_law import UQScalingLawSolver; print('Unified MP-SL solver OK')"
```

*(服务器上已存有 `runs/acl_final/priors_{4d_gpt,7d_slimpajama,17d_pile}_100pct.{npz,json}` 与 `runs/acl_final/diagnostics/spectrum_{4,7,17}d.json`，**无需重跑 Fisher/梯度提取，也无需重训任何 120M/122M 代理模型**！)*

---

## 1. Stage 0 (`G0`, ~2 分钟 GPU)：Token-Level 零窗口谱斜率审计

在启动闭环预训练前，先运行 2 分钟只读 GPU 审计，检查直接取 `lm_head` 输入（零 span 长度超参）的 `token_level` 协方差谱是否优于或持平当前 `segments64`：

```bash
cd "$UQ_EXPLORE_ROOT"
python scripts/audit_token_level_spectrum.py --domains 4  --gpu 0
python scripts/audit_token_level_spectrum.py --domains 7  --gpu 0
python scripts/audit_token_level_spectrum.py --domains 17 --gpu 0
python scripts/check_g0_token_level.py
```

- **产出**：`runs/acl_final/diagnostics/spectrum_{4,7,17}d_with_token_level.json` 与 `g0_token_level_audit.json`。
- **执行规则**：
  - 将 `g0_token_level_audit.json` 输出留档回传；
  - 若无人工指令切换，**直接沿用 [`run_manifest.json`](run_manifest.json) 中已冻结的配比**立即进入 Stage 1 闭环预训练（`segments64` 已在本地完成全量跨尺度与随机先验验证，绝不中途随意改配比）。

---

## 2. Stage 1：P0 核心确认性闭环预训练（严格按优先级执行）

全部精确配比 $h^*$、数据池大小、随机种子与每域预期重复轮数均以 [`run_manifest.json`](run_manifest.json) 为唯一准绳。

### 2.1 `G1`：`LLaMA-310M / 20B` 稀缺有限池 `w_SingleWiki_2B`（**3 runs, 195 GPU-h**，`8×1` DDP, `seed=6000`）

- **数据设置**：仅将 `train_wikipedia.bin` 截断为前 **`2.0B`** 唯一 token，其余 6 域使用现有 `7.0B` 分片；所有方法对称接收相同 2B 元数据；超出单域容量时使用公平多 epoch 独立随机打乱循环采样；测试集仍使用不相交 `16.0M` `test_wikipedia.bin`。
- **3 个必跑 Run**（`scripts/train_llama_phase2.py`，保存 `hf_ckpt/`，每 5B/10B/15B/20B 评测）：
  1. `sp310m_acl_Wiki2B_DZOfficial_c1wor_M5`：`h = [0, 0, 0, 0, 0, 0, 1.000000]`（`wiki 10.0x`）
  2. `sp310m_acl_Wiki2B_UniformAux`：`h = [0.129981 × 6, 0.220116]`（`wiki 2.20x`，其余 6 域各 `0.37x`）
  3. `sp310m_acl_Wiki2B_MPSL_c1wor_M5`：`h = [0.000093, 0.380006, 0.399507, 0.000093, 0.000093, 0.000093, 0.220116]`（`wiki 2.20x, c4 1.14x, book 1.09x`）

### 2.2 `G2`：`LLaMA-310M / 20B` 偏斜专业目标 `w_CodeMath`（**3 runs, 195 GPU-h**，`8×1` DDP, `seed=6000`）

- **目标权重**：`w = [0.20 arxiv, 0, 0, 0.45 github, 0, 0.35 stackexchange, 0]`（7B/域数据池）。
- **3 个必跑 Run**：
  1. `sp310m_acl_CodeMath_TargetMatch`：`h = [0.200000, 0, 0, 0.450000, 0, 0.350000, 0]`（`gh 1.29x, se 1.00x`）
  2. `sp310m_acl_CodeMath_DZOfficial_M5`：`h = [0.188124, 0.000097, 0.000097, 0.308297, 0.000097, 0.503191, 0.000097]`（`se 1.44x`）
  3. `sp310m_acl_CodeMath_MPSL_M5`：`h = [0.168563, 0.000097, 0.000097, 0.400918, 0.000097, 0.430129, 0.000097]`（`se 1.23x, gh 1.15x`）

### 2.3 `G3`：`LLaMA-310M / 20B` 规范 `w_macro` + 全员 8-Task 零样本 NLP（**3 runs, 195 GPU-h + ~0.5h eval**，`8×1` DDP, `seed=6000`）

- **干净复用**：`runs/phase2_slimpajama_310m/sp310m_04_RegMix_M48`（已核验为 `8×1` DDP, `seed=6000`, `2.11052`）。
- **3 个必跑 Run**：
  1. `sp310m_acl_Macro_Uniform_8x1`：`h = [0.142857 × 7]`
  2. `sp310m_acl_Macro_DZOfficial_M5_8x1`：`h = [0.109753, 0.114494, 0.128070, 0.083786, 0.145303, 0.168478, 0.250116]`
  3. `sp310m_acl_Macro_MPSL_M5_8x1`：`h = [0.080876, 0.062553, 0.513828, 0.076476, 0.073467, 0.085318, 0.107483]`（`c4 1.47x`，记录实际 epoch）
- **统一 8-Task 零样本 `lm-eval`（对上述全部 10 个 `8×1` 310M checkpoint，含 `G1`、`G2`、`G3` 及复用 `RegMix_M48`）**：
  
  ```bash
  python scripts/eval_acl_downstream.py \
      --checkpoints \
        Macro_Uniform=runs/acl_final/sp310m_acl_Macro_Uniform_8x1/hf_ckpt \
        Macro_DZOfficial_M5=runs/acl_final/sp310m_acl_Macro_DZOfficial_M5_8x1/hf_ckpt \
        Macro_RegMix_M48=runs/phase2_slimpajama_310m/sp310m_04_RegMix_M48/hf_ckpt \
        Macro_MPSL_M5=runs/acl_final/sp310m_acl_Macro_MPSL_M5_8x1/hf_ckpt \
        CodeMath_TargetMatch=runs/acl_final/sp310m_acl_CodeMath_TargetMatch/hf_ckpt \
        CodeMath_DZOfficial_M5=runs/acl_final/sp310m_acl_CodeMath_DZOfficial_M5/hf_ckpt \
        CodeMath_MPSL_M5=runs/acl_final/sp310m_acl_CodeMath_MPSL_M5/hf_ckpt \
        Wiki2B_DZOfficial=runs/acl_final/sp310m_acl_Wiki2B_DZOfficial_c1wor_M5/hf_ckpt \
        Wiki2B_UniformAux=runs/acl_final/sp310m_acl_Wiki2B_UniformAux/hf_ckpt \
        Wiki2B_MPSL=runs/acl_final/sp310m_acl_Wiki2B_MPSL_c1wor_M5/hf_ckpt \
      --tokenizer TinyLlama/TinyLlama_v1.1 \
      --num_fewshot 0 --batch_size auto --device cuda:0 --dtype bfloat16 \
      --out_dir runs/acl_final/downstream_310m
  ```

### 2.4 `G4-A`：`GPT-500M / 8B` `w0_Macro` 3 种子 + 满定 `M=15` SOTA（**10 runs, 225 GPU-h**，`4×1` DDP）

复用 `scripts/train_gpt_worker.py`（`world_size=4, micro_bs=32, tokens_per_step=131072, peak_lr=3.5e-4, min_lr=3.5e-5, warmup_frac=0.02, tokens=8000000000, domain_config=configs/domains_4d_local.json`）；干净复用 `gpt500m_run_00_w0_Macro_Uniform (seed=5000 = 2.0385)`：

1. **`MP-SL_M5`** × 3 seeds (`5000, 5001, 5002`)：`h = [0.330155, 0.142915, 0.245712, 0.281218]`
2. **`DZ-Official_M5`** × 3 seeds (`5000, 5001, 5002`)：`h = [0.335483, 0.135147, 0.230519, 0.298851]`
3. **`Uniform`** × 2 补齐 seeds (`5001, 5002`)：`h = [0.25, 0.25, 0.25, 0.25]`
4. **`Shukor-Add_M15`** (`seed=5000`，满定 3× 预算，必跑)：`h = [0.345096, 0.160582, 0.212423, 0.281899]`
5. **`Chameleon_f0`** (`seed=5000`，单 $f_0$ SOTA，必跑)：`h = [0.239881, 0.245720, 0.278436, 0.235962]`

### 2.5 `G4-B`：`GPT-500M / 8B` 三个偏斜目标（**6 runs, 135 GPU-h**，`4×1` DDP, `seed=5000`）

干净复用 3 条历史 `TargetMatch (h=w)`（`w1=1.5661`, `w2=2.3504`, `w3=2.3478`）：

- `w1_CodeMath`: `MP-SL_M5` `[0.168025, 0.312128, 0.378928, 0.140919]` + `DZ-Official_M5` `[0.188530, 0.234469, 0.414502, 0.162499]`
- `w2_Knowledge`: `MP-SL_M5` `[0.553789, 0.053994, 0.129997, 0.262221]` + `DZ-Official_M5` `[0.541443, 0.062201, 0.127597, 0.268759]`
- `w3_PG19_Heavy`: `MP-SL_M5` `[0.213883, 0.089186, 0.095322, 0.601609]` + `DZ-Official_M5` `[0.205851, 0.088435, 0.096191, 0.609523]`

---

## 3. Stage 2：P1 补充项（完成 P0 后按卡时余量顺序执行，共 **3 runs, 67.5 GPU-h，先返回前面的实验结果**）

1. `gpt500m_acl_w0_RegMix_M15_s5000` (`22.5h`)：`h = [0.482246, 0.098153, 0.169916, 0.249685]`（满定 `M=15`）
2. `gpt500m_acl_w1_CodeMath_MPSL_woConflict_M5_s5000` (`22.5h`)：`h = [0.163007, 0.304825, 0.395591, 0.136577]`（全场唯一 `Full vs w/o Conflict` 配比 L1 差异达 `0.068` 的闭环消融）
3. `gpt500m_acl_w0_DZOfficial_M15_s5000` (`22.5h`)：`h = [0.401589, 0.170479, 0.160212, 0.267720]`（满定 3× 预算规范 `DZ-Official`）

---

## 4. 算力总预算与回传交付清单

| 阶段         | 内容                                                                                 | Runs   | 预估 GPU-h   | 8 卡耗时       |
|:----------:|:---------------------------------------------------------------------------------- |:------:|:----------:|:-----------:|
| **G0**     | 3 基准 `token_level` 谱审计                                                             | 0      | ~0.1h      | ~2 min      |
| **G1–G3**  | `LLaMA-310M / 20B` (`Wiki2B` + `CodeMath` + `Macro` + 8-task `lm-eval`)            | 9      | 585.5h     | ~3.05 天     |
| **G4-A/B** | `GPT-500M / 8B` (`w0` 3-seed + `Shukor_M15` + `Chameleon` + 3 偏斜 `MP-SL`/`DZ-Off`) | 16     | 360.0h     | ~1.88 天     |
| **P0 合计**  | **100% 规范 `DZ-Official` + 统一 `MP-SL` 全套核心闭环**                                      | **25** | **945.6h** | **~4.93 天** |
| **P1 可选**  | `GPT RegMix_M15` + `w/o Conflict (w1)` + `DZ-Official_M15 (w0)`                    | +3     | +67.5h     | +0.35 天     |

**完成后请打包回传以下目录/文件**（不含权重 `.pt/.safetensors`，保留全部 JSON/CSV/日志）：

1. `runs/acl_final/diagnostics/spectrum_{4,7,17}d_with_token_level.json` & `g0_token_level_audit.json`
2. `runs/acl_final/sp310m_acl_*/` 下的全部 `summary.json` / `eval_history.json` / `train.log`
3. `runs/acl_final/downstream_310m/acl_downstream_summary.{json,md}`
4. `runs/acl_final/gpt500m/` 下的全部 `*.json` 与训练日志
5. 原始执行记录（标明每个 run 的实际 `world_size`、`tokens_actual`、`actual_epochs`、`test_domain_nll` 与 `weighted_test_nll`）。
