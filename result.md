# Final Experiment Synchronization Plan (`paper/result.md`)
# ACL 2027 论文终稿实验总清单（唯一统一版 `MP-SL` + 100% 规范 `DZ-Official`）

> **Synchronized With / 同步版本**: [`paper/article/main.tex`](article/main.tex) & [`deliver/run_manifest.json`](../deliver/run_manifest.json)
> - **唯一统一公式（`MP-SL`, $3K+2$ 拟合参数，零 Taylor 近似、零人为上限）**：
>   $$\hat{L}_i(h \mid N, D) = c_i \left(\frac{x_i^*(h, N)}{1 + \gamma Q_i(h)}\right)^{-b_i} + A_i \left(\hat{D}\sum_{k=1}^K T_{ik}(\kappa)\, h_k\right)^{-a_i} + E_i, \quad \kappa \in [0, 1],\; \gamma \ge 0.$$
> - **规范基线铁律**：全部 `DZ` 基线一律使用原作者规范 **`DZ-Official` (`5K+1`, 可学习 $H \ge 0$, MSE, Basin-Hopping + L-BFGS-B)**；经核查，历史 `LLaMA-310M` 和 `GPT-500M` 的旧 `DZ` 闭环均实为旧版 `DZ_Eq3`（或 `4×2` DDP），**一律不冒充复用**。`GPT-500M` 新增多参数 SOTA 基线（`Shukor-Add`, `RegMix`）统一使用严格过定的完整代理预算 `M=15`。`Wiki2B` 采用三组核心对照（`DZ-Official+c1_wor`、`Uniform-Aux`、`MP-SL_M5+c1_wor`，不加 `Matched-Aux`）。

---

## 1. Completed & Locked Offline / Mechanistic Results (100% DONE, 0 GPU Needed)

### 1.1 Codebase & Analytical Gradient Verification (`code/` & `deliver/code/`)
- **[`code/solvers/uq_scaling_law.py`](../code/solvers/uq_scaling_law.py)**（已同步至 [`deliver/code/solvers/uq_scaling_law.py`](../deliver/code/solvers/uq_scaling_law.py)）：精确有效容量冲突项 + 解析梯度，中心差分误差 $\le 5.0\times 10^{-10}$，外层 $h$ 梯度余弦相似度 `1.000000`。
- **[`code/scripts/run_final_cpu_suite.py`](../code/scripts/run_final_cpu_suite.py)**（已同步至 [`deliver/code/scripts/run_final_cpu_suite.py`](../deliver/code/scripts/run_final_cpu_suite.py)）：精确 `c1_wor` 有限池求解梯度。

### 1.2 Offline Main Table, Figures & Zero-GPU P0 Strengthening Suite (All Populated in `paper/article/`)
- **Table 1 & Fig. 1 (`fig_mre_sweep.pdf` — Cross-Scale First: 7D, 4D || High-$K$ In-Scale: 17D；含全部 6 基线含 `DML-Exp`)**：
  - **同低预算 `M=5` (20 rand)**：`MP-SL` 三基准 `Dom MRE` 与 `w-MRE` 全部 **#1**：
    - 7D SlimPajama (`122M→310M`): **`3.75±0.67%`** (`w-MRE 3.08%`, `ρ .902`, `20/20` 胜 `DZ-Official 6.38%`, `160/160` 全预算完胜)
    - 4D GPT (`120M→500M`): **`6.18±2.09%`** (`w-MRE 5.01%`, `17/20` 胜 `DZ-Official 7.88%`, `20/20` 胜 `Shukor-Add 20.17%`)
    - 17D Pile (`1B/25B`, In-Scale): **`2.80±0.49%`** (`w-MRE 1.44%`, `ρ .901`, `reg .007`, $M\le 15$ 胜 `Shukor-Add` `137/140 = 97.9%`)
  - **高预算过定对比 (`7D M=24` 全员严格过定、`4D M=15` 全员严格过定、`17D M=15` $3\times$预算)**：
    - 仅用 `M=5`，`MP-SL` 仍全面击败 **全部 6 个严格过定基线**（7D `3.75%` vs `6.50%–10.97%`；4D `6.18%` vs `7.50%–20.77%`），在 17D 打平 $3\times$ 预算 `Shukor-Add` (`2.80%`) 且 $\rho$ 更高 (`.901 > .872`)。
    - 同预算 (`M=24/15/15`) 下，`MP-SL` 三基准 `Dom MRE` 全部 **#1** (`3.28%`, `5.90%`, `2.20%`)；Full-$M$ (`48/15/43`) 完整表归档于 Appendix F。
- **Table 2 & Appendix G（零 GPU P0 补强已全部完成，数据存于 [`p0_cpu_strengthening.json`](article/data/p0_cpu_strengthening.json)）**：
  1. **三模块正交消融 (Table 2A)**：`w/o Anchor` 7D 爆至 `7.72±5.26%` / 4D `10.71±5.61%`；`w/o Synergy` 退化回 `6.39%` / `11.04%`；旧版 `Additive Conflict (+γQ)` 使 4D 退化至 `8.73%`，精确有效容量冲突彻底消除漂移。
  2. **Prior Randomization (Appendix G, Table 5A)**：在异质语料上，真实先验显著击败 `Constant-Alpha`（4D 胜率 **`85.0%`**, `5.79% vs 7.63%`；17D **`65.0%`**）与 `Shuffled-Alpha`（4D **`60.9%`**；17D **`77.3%`**, `2.83% vs 3.08%`），真实几何击败 `Shuffled-Geometry`（4D **`56.5%`**；17D **`52.0%`**）；在同质 7D 上锚定缩放家族与正向协同主导增益。
  3. **Loss-Surface Diagnostics (Appendix G, Table 5B)**：`M=5` 下 `MP-SL` 在 17D (`C-RMSE 0.1107` vs `DZ 0.1353 / Shukor 0.2056`) 和 7D (`0.0500` vs `0.0669 / 0.0517`) 均居 #1，同时正面解释为何无缩放的 `Shukor` 跨尺度 MRE 高达 `20.2%` 却保持低居中形状误差（`0.020–0.027`）。
  4. **Direct $\Delta_N$ Capacity-Conflict 检验 & 4-Cell 符号误差 (Appendix G, Table 5C)**：消去 $E_i$ 与数据项后，`MP-SL` (`M=5`) 将 $\Delta_N$ MAE 较 `DZ-Official` 砍半（`0.0449` vs `0.0990`, `-54.6%`），并在高冲突组 (`high-Q`) 取得全方法最低误差（`0.0391`）。
  5. **统一版 1,001 组 4D GPT Census + 常数偏移校准 (Appendix D, Fig. 4)**：单尺度 `6.64±3.61%` $\to$ `+1 Uniform` 联合重拟合 **`1.71±0.44%`**（`w-MRE 1.32%`），在 **`65.4%`** 子集上击败常数偏移校准并将 Spearman $\rho$ 从 **`0.909 → 0.941`**（偏移校准 $\rho$ 停留在 `0.909`）。
  6. **2×3 光谱提取 × 冲突形式交叉消融 (Appendix G, Table 5D)**：清晰拆解 `LocalSpan-64` 相对 `Seq-Mean` 及 `Eff-Capacity` 相对 `Additive` 的各自独立贡献；`M=5` 全部 20 子集 `γ > 1e-3` 激活率 `100%`。

---

## 2. Pending Server GPU Confirmation Batch (100% Canonical `DZ-Official`, Mapped 1-to-1 to `deliver/run_manifest.json`)

### 2.1 Verified Clean Historical Reuse (ONLY 5 Runs — Zero Legacy `DZ_Eq3`!)
1. `LLaMA-310M w_macro`: **`RegMix_M48 (8×1 DDP, seed 6000) = 2.11052` (PPL `8.2526`)** — 拓扑、种子、池完全一致。
2. `GPT-500M w0_Macro`: **`Uniform (seed 5000) = 2.0385` (PPL `7.679`)**。
3. `GPT-500M` 3 Skewed Targets: **`TargetMatch (h=w)`** — `w1_CodeMath = 1.5661`, `w2_Knowledge = 2.3504`, `w3_PG19_Heavy = 2.3478`。

### 2.2 Tier P0 — Core Confirmation Batch (`25 runs`, `945.6 GPU-h`, ~4.9 天 on 8 GPUs)

| Tag in LaTeX | Group | Exact New Runs (All Canonical `DZ-Official` & Unified `MP-SL`) | Runs | GPU-h |
| :---: | :---: | :--- | :---: | :---: |
| **`E-P0.1`** | **G0** | 3 基准 `lm_head` 零窗口 `token_level` 谱审计（`audit_token_level_spectrum.py` + `check_g0_token_level.py`） | 0 | **~0.1h** |
| **`E-P0.2`** | **G1** (`310M Wiki2B`) | ① `DZ-Official_M5+c1_wor` (`100% Wiki`, 10x)<br>② `Uniform-Aux` (`22.01% Wiki + 13.00%×6`)<br>③ **`MP-SL_M5+c1_wor`** (`22.01% Wiki + 39.95% C4 + 38.00% Book`) | 3 | **195.0h** |
| **`E-P0.3`** | **G2** (`310M CodeMath`) | ① `TargetMatch (h=w)`<br>② `DZ-Official_M5`<br>③ **`MP-SL_M5`** (`16.86% ArXiv, 40.09% GitHub, 43.01% SE`) | 3 | **195.0h** |
| **`E-P0.4`** | **G3** (`310M Macro`) | ① `Uniform (8×1)`<br>② `DZ-Official_M5 (8×1)`<br>③ **`MP-SL_M5 (8×1)`** + 全部 10 个 `8×1` 310M checkpoint 统一跑 8-Task `lm-eval` | 3 + eval | **195.5h** |
| **`E-P0.5`** | **G4-A/B** (`500M GPT`) | • `w0_Macro`: **`MP-SL_M5` ×3s**, **`DZ-Official_M5` ×3s**, `Uniform` ×2s (`5001/5002`), **`Shukor-Add_M15` (`s5000`)**, **`Chameleon_f0` (`s5000`)** (10 runs = `225h`)<br>• 3 Skewed (`w1/w2/w3`, `s5000`): **`MP-SL_M5` ×3** + **`DZ-Official_M5` ×3** (6 runs = `135h`) | 16 | **360.0h** |

### 2.3 Tier P1 — Optional Secondary Add-ons (`3 runs`, `+67.5 GPU-h`)
1. `GPT-500M w0_Macro RegMix_M15 (s5000)` (`22.5h`, 满定 3× 预算)
2. `GPT-500M w1_CodeMath MP-SL w/o Conflict (s5000)` (`22.5h`, 全场唯一 `L1=0.068` 闭环 Conflict 消融)
3. `GPT-500M w0_Macro DZ-Official_M15 (s5000)` (`22.5h`, 满定 3× 预算规范 `DZ-Official`)

*(注：全部精确冻结配比 $h^*$、数据池大小、每域重复轮数与执行指令均保存在机读清单 [`deliver/run_manifest.json`](../deliver/run_manifest.json) 与 [`deliver/readme_e.md`](../deliver/readme_e.md) 中。)*
