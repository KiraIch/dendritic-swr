# `dendritic-swr` 完整技術報告與實驗紀錄（Technical Report & Experiment Log）

**專案名稱**：雙隔室樹突門控 ＋ 睡眠尖波漣漪鞏固系統（Dendritic-SWR Continual Learner）  
**測試骨幹**：`Qwen/Qwen2.5-0.5B`、`Qwen/Qwen3.5-0.8B`、`Qwen/Qwen3.5-2B`  
**雲端硬體**：NVIDIA L4 GPU（24GB VRAM，`bfloat16` AMP + TF32 + `float32` Master Weights）  
**基準資料集**：
1. `HuggingFaceFW/fineweb-edu`（`sample-10BT`，6 領域連續知識流 × 2,000 筆/領域）
2. `high_shift` 高遺忘壓力基準（Python 程式碼、GSM8K 數學、PubMedQA 醫學、Finance-Alpaca 金融、日文維基、德文維基 × 1,000 筆/領域）

---

## 1. 摘要與核心結論（Executive Summary）

大型語言模型在連續領域微調（Continual Fine-Tuning）中面臨嚴重的**穩定性–可塑性困境（Stability–Plasticity Dilemma）**：直接更新低秩轉接器（如 LoRA）會覆蓋舊任務的表徵子空間導致災難性遺忘；過度施加正則化（如 EWC）則會抑制新任務學習。

本專案實作並驗證了一套受生物神經科學啟發的**雙階段閉環連續學習系統（`dendritic-swr`）**，結合：
1. **雙隔室錐體神經元 FFN（`TwoCompartmentFFN`）**：凍結預訓練骨幹，將「基底慢權重通路（Rank-4 新皮層轉接器）」與「頂端樹突快權重通路（$K=8$ 稀疏 Top-2 路由樹突分支）」透過鈣離子重合偵測門控（Coincidence Gating）分離。
2. **海馬迴尖波漣漪記憶緩衝區（`HippocampalSWRBuffer`）**：依據 Token 預測驚奇度（Surprisal）動態篩選高驚奇度片段存入 CPU 記憶槽，並於睡眠後維持 25% 跨任務均等保留池（Reservoir）。
3. **固定 Teacher 離線睡眠鞏固（`SWRConsolidator` v2）**：在睡眠期對慢權重建立固定快照作為 Teacher，透過 KL 散度蒸餾 ＋ 乾淨 CE 錨點 ＋ 睡眠前 L2 慢權重錨點，將頂端樹突學到的新知識平穩寫入新皮層慢權重，隨後重置飽和樹突分支以恢復可塑性。

### 核心實驗成果總覽（Suites 1–5 完整驗證）
1. **多種子統計顯著性（3 Seeds: `42, 123, 2026` @ `Qwen/Qwen3.5-0.8B`）**：
   `dendritic_swr` 達成 **`16.2494 ± 0.1583`** Avg Final PPL 與 **`0.01% ± 0.01%`** 近乎零遺忘（正向 BWT `+0.0048 ± 0.0007`），以雙尾成對 t 檢定顯著超越 `LoRA`（`16.5636`, `p = 0.0087`）、`EWC`（`16.5485`, `p = 0.0006`）與 `LoRA + Random Replay`（`16.5456`, `p = 0.0044`）。
2. **高遺忘壓力基準（`high_shift` 異質任務流）**：
   當 `LoRA`（`40.28%`）、`EWC`（`39.56%`）、`SI`（`36.42%`）與 `O-LoRA`（`47.34%`）全部發生嚴重災難性遺忘時，`dendritic_swr` 將遺忘率壓低 **8.1 倍**至 **`4.97%`**（對比 `lora_replay` `11.86%` 與 `der` `7.53%`），且在 **BWT（`-0.0456`）與 FWT（`+0.0398`）全場第一**。
3. **同家族跨尺度正縮放（`Qwen/Qwen3.5-0.8B → 2B`）**：
   在 `Qwen/Qwen3.5-2B` 上，`dendritic_swr` 達成 **`12.9294`** Avg Final PPL、**`0.00%` 遺忘率**、`+0.0063` 正向 BWT 與 `+0.0468` FWT（全指標第一），且受惠於分段睡眠反向傳播最佳化，峰值顯存僅 **`8.144 GB`**（遠低於 24GB L4 上限）。
4. **參數量對齊與元件消融（Suite 1）**：
   將 LoRA 放大至與清醒期樹突同參數量（`lora_param_matched`, `rank=260` = `12.78M` eval params）反而使遺忘惡化至 **`2.60%`**（`16.5628` PPL），證明效能來自雙隔室快慢分離架構而非參數量；拿掉固定 Teacher 快照（`dendritic_no_frozen_teacher`）則會崩潰至 `27.5235` PPL（`28.09%` 遺忘），驗證固定快照為不可或缺的關鍵元件。

---

## 2. 系統架構與數學公式（Architecture & Mathematical Formulation）

### 2.1 雙隔室錐體神經元層（[dendritic_layer.py](file:///Users/hibiki/Desktop/Japan/SideProject/dendritic-swr/src/models/dendritic_layer.py)）

對每個 Transformer Block 的 `mlp` 層，以 `TwoCompartmentFFN` 包裝凍結的預訓練基底 $\text{MLP}_{\text{base}}$：

1. **基底通路（Basal / Neocortical Slow Pathway）**：
   $$\mathbf{h}_{\text{neo}}(\mathbf{x}) = \text{MLP}_{\text{base}}(\mathbf{x}) + \frac{\alpha_{\text{slow}}}{r} \, W_B W_A \mathbf{x}, \quad r = 4, \; \alpha_{\text{slow}} = 8.0$$
2. **頂端樹突通路（Apical Context Pathway, $K=8, \text{Top-}2$）**：
   $$\mathbf{c}_t = \text{LayerNorm}\!\left(\frac{\sum_{j=0}^{W-1} \gamma^j \mathbf{x}_{t-j}}{\sum_{j=0}^{W-1} \gamma^j}\right), \quad \mathbf{h}_{\text{apical}, t} = \sum_{k \in \mathcal{T}_t} w_{t,k} \left(\text{SiLU}(\mathbf{c}_t D_k) U_k\right)$$
3. **鈣離子重合偵測門控（Coincidence Gating）**：
   $$\mathbf{h}_{\text{out}} = \mathbf{h}_{\text{neo}} \odot \left(1 + 0.5\tanh(\boldsymbol{\alpha}) \odot \tanh(\mathbf{h}_{\text{apical}})\right)$$
4. **嚴格梯度隔離**：`wake` 僅更新頂端樹突、`sleep` 僅更新 `slow_A/slow_B`、`eval` 全凍結並預設關閉樹突（`use_dendrites=False`），且睡眠期 Teacher（`_override_slow is not None`）不改寫 `branch_usage`。

### 2.2 離線睡眠鞏固蒸餾器 v2（[consolidation.py](file:///Users/hibiki/Desktop/Japan/SideProject/dendritic-swr/src/models/consolidation.py)）

$$\mathcal{L}_{\text{sleep}} = \underbrace{T^2 \, \text{KL}\!\left(\sigma(\mathbf{z}_T / T) \,\|\, \sigma(\mathbf{z}_S^{\text{pert}} / T)\right)}_{\text{Stationary Teacher KL }(T=2.0)} + \lambda_{\text{CE}} \underbrace{\mathcal{L}_{\text{CE}}(\mathbf{z}_S^{\text{clean}}, \mathbf{y})}_{\text{Clean CE Anchor }(\lambda_{\text{CE}}=0.5)} + \frac{\lambda_{\text{anchor}}}{2} \underbrace{\|\theta_{\text{slow}} - \theta_{\text{slow}}^{(0)}\|_2^2}_{\text{Pre-Sleep L2 Anchor }(\lambda_{\text{anchor}}=0.5)}$$

---

## 3. 實驗設定與參數量對照（Experimental Setup）

| 項目 | 設定值 |
| --- | --- |
| 預訓練骨幹 | `Qwen/Qwen2.5-0.5B`、`Qwen/Qwen3.5-0.8B`、`Qwen/Qwen3.5-2B` |
| 資料流基準 | `fineweb_edu`（6 領域 × 2,000 筆）與 `high_shift`（Code/Math/Med/Fin/JA/DE × 1,000 筆） |
| 訓練超參數 | `seq_len=256`, 有效 batch=16（0.5B/0.8B: `4×4`; 2B: `2×8`）, `wake_lr=5e-4`, `sleep_lr=1e-4`, `sleep_steps=50` |
| 評估指標 | $\text{Avg Final PPL}$、$\text{BWT}_{\text{NLL}} = \frac{1}{T-1}\sum_{j=0}^{T-2}(L_{j,j}-L_{T-1,j})$、$\text{FWT}_{\text{NLL}} = \frac{1}{T-1}\sum_{j=1}^{T-1}(L_{-1,j}-L_{j-1,j})$（$L_{-1,j}$ 為 Zero-shot 基準） |
| 評估模型來源 | `final_results.json` 量測每個任務結束當下的最終模型狀態（`loss_matrix[T-1]`，而非 `best.pt`） |

### 3.1 參數量對照（`Qwen/Qwen3.5-0.8B` 實測 Eval Params）

| 方法 / 模式 | Eval Params | 相對 Rank-4 LoRA | 說明 |
| --- | ---: | ---: | --- |
| `dendritic_swr`（推論 `use_dendrites=False`） | `196,608` | **$1.0\times$** | 僅啟用 Rank-4 新皮層慢權重 |
| `lora` / `ewc` / `lora_replay` / `o_lora` / `der` / `si` | `196,608` | $1.0\times$ | Rank-4 MLP LoRA |
| `lora_param_matched`（`rank=260`） | `12,779,520` | **$65.0\times$** | 對齊 `dendritic_swr` 清醒期可訓練參數量 |

---

## 4. 完整實驗結果（Main Results）

### 4.1 `Qwen/Qwen2.5-0.5B`（`fineweb_edu`, `seed=42`）

| Method | Avg Final PPL (↓) | BWT (NLL, ↑) | BWT (PPL, ↑) | Forgetting Rate (↓) | FWT (NLL, ↑) | Peak VRAM (GB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`dendritic_swr` (v2)** | **14.4958** | **+0.0019** | **+0.0285** | **0.00%** | +0.0010 | 7.154 |
| `dendritic_swr` (v1 消融) | 27.3674 | +2.3665* | +4085.18* | 11.33% | -2.7917 | 5.852 |
| `lora` | 14.5063 | -0.0105 | -0.1522 | 1.06% | +0.0006 | 3.986 |
| `ewc` | 14.5019 | -0.0107 | -0.1547 | 1.08% | **+0.0012** | 4.855 |

### 4.2 `Qwen/Qwen3.5-0.8B` 完整基線對比（`fineweb_edu`, `seed=42`, Suites 2 & v2）

| Method | Avg Final PPL (↓) | BWT (NLL, ↑) | Forgetting Rate (↓) | FWT (NLL, ↑) | Peak VRAM (GB) | Wall-Clock (s) | Eval Params |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`dendritic_swr` (v2)** | **16.1949** | **+0.0052** | **0.00%** | +0.0785 | 11.156 | 1801.0* | 196,608 |
| `si` | 16.2706 | -0.0102 | 1.03% | +0.0737 | 6.224 | 826.9 | 196,608 |
| `der` | 16.2727 | -0.0127 | 1.28% | **+0.0791** | 8.584 | 946.0 | 196,608 |
| `o_lora` | 16.4377 | -0.0179 | 1.81% | +0.0690 | 6.223 | 1037.3 | 196,608 |
| `lora_replay` | 16.4520 | -0.0157 | 1.59% | +0.0672 | 6.696 | 1022.0* | 196,608 |
| `lora` | 16.4675 | -0.0170 | 1.72% | +0.0665 | 6.221 | 786.0* | 196,608 |
| `ewc` | 16.4796 | -0.0184 | 1.86% | +0.0679 | 7.639 | 857.0* | 196,608 |
| `lora_param_matched` (`rank=260`) | 16.5628 | -0.0257 | 2.60% | +0.0659 | 6.513 | 811.7 | 12,779,520 |

<sub>*`seed=42` 的四組基礎方法耗時係由各對應 `train.log` 起始／結束時間戳直接核算（`dendritic_swr` 於 `s123` / `s2026` 實測 `wall_clock_sec` 分別為 `1913.7 s` 與 `1915.3 s`）。</sub>

### 4.3 多種子統計顯著性檢定（`Qwen/Qwen3.5-0.8B`, Seeds `42, 123, 2026`, Suite 3）

| Method | Avg Final PPL (mean ± std) | BWT NLL (mean ± std) | Forgetting % (mean ± std) | FWT NLL (mean ± std) | 成對 t 檢定 vs `dendritic_swr` |
| --- | ---: | ---: | ---: | ---: | --- |
| **`dendritic_swr`** | **16.2494 ± 0.1583** | **+0.0048 ± 0.0007** | **0.01% ± 0.01%** | **+0.0796 ± 0.0010** | - |
| `lora_replay` | 16.5456 ± 0.1742 | -0.0177 ± 0.0018 | 1.79% ± 0.18% | +0.0690 ± 0.0017 | `t = -15.10, p = 0.0044` |
| `ewc` | 16.5485 ± 0.1624 | -0.0195 ± 0.0011 | 1.97% ± 0.11% | +0.0692 ± 0.0014 | `t = -41.45, p = 0.0006` |
| `lora` | 16.5636 ± 0.2049 | -0.0194 ± 0.0031 | 1.96% ± 0.32% | +0.0683 ± 0.0016 | `t = -10.67, p = 0.0087` |

### 4.4 高遺忘壓力基準（`high_shift`: Code/Math/Med/Fin/JA/DE, `Qwen/Qwen3.5-0.8B`, Suite 4）

| Method | Avg Final PPL (↓) | BWT (NLL, ↑) | Forgetting Rate (↓) | FWT (NLL, ↑) | Peak VRAM (GB) | Wall-Clock (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`dendritic_swr`** | 11.9317 | **-0.0456** | **4.97%** | **+0.0398** | 9.678 | 1246.6 |
| `der` | **11.9064** | -0.0724 | 7.53% | +0.0025 | 8.583 | 512.0 |
| `lora_replay` | 12.2278 | -0.1117 | 11.86% | -0.0395 | 6.696 | 459.8 |
| `si` | 13.8479 | -0.3016 | 36.42% | -0.0579 | 6.224 | 417.4 |
| `ewc` | 14.1146 | -0.3219 | 39.56% | -0.0531 | 7.640 | 451.7 |
| `lora` | 14.2073 | -0.3289 | 40.28% | -0.0629 | 6.223 | 404.2 |
| `o_lora` | 14.7725 | -0.3734 | 47.34% | -0.0493 | 6.223 | 423.3 |

### 4.5 同家族跨尺度縮放（`Qwen/Qwen3.5-2B`, `fineweb_edu`, `seed=42`, Suite 5）

| Method | Avg Final PPL (↓) | BWT (NLL, ↑) | Forgetting Rate (↓) | FWT (NLL, ↑) | Peak VRAM (GB) | Wall-Clock (s) | Eval Params |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`dendritic_swr`** | **12.9294** | **+0.0063** | **0.00%** | **+0.0468** | 8.144 | 3218.8 | 393,216 |
| `ewc` | 13.1028 | -0.0173 | 1.75% | +0.0387 | 6.902 | 1522.8 | 393,216 |
| `lora_replay` | 13.1369 | -0.0163 | 1.65% | +0.0369 | 6.432 | 1415.0 | 393,216 |
| `lora` | 13.1458 | -0.0195 | 1.98% | +0.0385 | 6.192 | 1363.8 | 393,216 |

### 4.6 樹突開啟評估對照（Wake Pre-Sleep & `use_dendrites=True` vs `False`）

為驗證清醒期頂端樹突是否真實貢獻可塑性，且睡眠蒸餾並重置飽和分支後慢權重是否已完整吸收該知識，我們同步記錄了各任務睡眠前的 `wake_pre_sleep_ppls`（`use_dendrites=True`）與最終模型開啟／關閉樹突的最終 PPL 對照：

| 實驗組 | Avg Final PPL (`use_dendrites=False`) | Final PPL (`use_dendrites=True`) | Δ (`ON - OFF`) | Wake Pre-Sleep PPLs (`T0 → T5`, `use_dendrites=True`) |
| --- | ---: | ---: | ---: | --- |
| `Qwen3.5-0.8B` (`s123`, FineWeb) | 16.4278 | 16.4213 | `-0.0065` | `[16.34, 14.42, 18.02, 18.47, 14.81, 16.42]` |
| `Qwen3.5-0.8B` (`s2026`, FineWeb) | 16.1255 | 16.0967 | `-0.0288` | `[15.80, 14.19, 17.28, 18.65, 14.82, 15.96]` |
| `Qwen3.5-0.8B` (`high_shift`) | 11.9317 | 12.0329 | `+0.1012` | `[2.55, 2.95, 12.67, 19.40, 19.84, 12.45]` |
| `Qwen3.5-2B` (`s42`, FineWeb) | 12.9294 | 12.9258 | `-0.0036` | `[13.13, 11.12, 14.06, 13.75, 12.59, 12.70]` |

- **解讀**：睡眠鞏固並重置飽和分支後，關閉樹突（僅用 `196K–393K` 新皮層慢權重）與開啟樹突的最終 PPL 幾乎一致（在 FineWeb 上差異僅 `0.0036–0.0288`），證明頂端樹突於清醒期學到的任務知識已成功蒸餾並內化至慢權重，推論時無需保留頂端分支開銷。

---

## 5. 元件消融分析（Suite 1, `Qwen/Qwen3.5-0.8B`, `seed=42`）

| Variant | Avg Final PPL (↓) | BWT (NLL, ↑) | Forgetting Rate (↓) | FWT (NLL, ↑) | 消融結論 |
| --- | ---: | ---: | ---: | ---: | --- |
| **`dendritic_swr` (完整系統)** | 16.1949 | +0.0052 | **0.00%** | +0.0785 | 基準完整雙階段架構 |
| `dendritic_random_replay` | **16.1745** | +0.0048 | 0.02% | +0.0795 | 隨機重播同樣有效，唯獨遺忘微升 (`0.02%`) |
| `dendritic_no_l2_anchor` | 16.1833 | +0.0042 | 0.00% | **+0.0803** | 有固定 Teacher 與 CE 錨點時，L2 錨點可省 |
| `dendritic_no_ce_anchor` | 16.2232 | **+0.0087** | 0.02% | +0.0734 | 拿掉 CE 錨點使 PPL 微幅退化 (`+0.028`) |
| `dendritic_no_sleep` | 16.3622 | +0.0035 | 0.01% | +0.0693 | 不睡眠鞏固損失 `0.167` PPL 與 `FWT` |
| `lora_kl_replay` | 16.4606 | -0.0187 | 1.89% | +0.0686 | 無樹突門控時，KL 重播仍遺忘 `1.89%` |
| `lora_surprisal_replay` | 16.4887 | -0.0161 | 1.62% | +0.0667 | 僅驚奇度重播無法消除 LoRA 遺忘 |
| `lora_param_matched` (`rank=260`) | 16.5628 | -0.0257 | 2.60% | +0.0659 | 放大 LoRA 至 $65\times$ 參數反而加劇遺忘 |
| `dendritic_no_frozen_teacher` | 27.5235 | -0.2199 | 28.09% | -0.2080 | **拿掉固定 Teacher 快照立即發生共飄移崩潰** |

---

## 6. 完整實驗執行履歷表（Chronological Run Log）

| 日期 / 時間 (UTC) | 執行項目 | 硬體 | 關鍵結果 | 產物檔案 |
| --- | --- | --- | --- | --- |
| 2026-12-06 13:33–14:16 | `Qwen2.5-0.5B` v1 | L4 | PPL `27.3674`（定位共飄移 Bug） | [EXPERIMENT_LOG_v1.md](EXPERIMENT_LOG_v1.md) |
| 2026-12-06 15:16–15:58 | `Qwen2.5-0.5B` v2 | L4 | PPL **`14.4958`**, **`0.00%`** 遺忘 | [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) |
| 2026-12-07 02:51–03:55 | `Qwen3.5-0.8B` v2 | L4 | PPL **`16.1949`**, **`0.00%`** 遺忘 | [EXPERIMENT_LOG_qwen35_0.8b.md](EXPERIMENT_LOG_qwen35_0.8b.md) |
| 2026-12-07 08:49–09:12 | `Qwen3.5-0.8B` `lora_replay` | L4 | PPL `16.4520`, `1.59%` 遺忘 | [EXPERIMENT_LOG_qwen35_0.8b_lora_replay.md](EXPERIMENT_LOG_qwen35_0.8b_lora_replay.md) |
| 2026-12-07 18:57 UTC | Suite 1（8 組消融 + `rank=260`） | L4 | 證實固定 Teacher 關鍵性與參數對齊無效性 | [EXPERIMENT_LOG_suite1_ablations.md](EXPERIMENT_LOG_suite1_ablations.md) |
| 2026-12-08 02:28 UTC | Suite 2（`O-LoRA`, `DER++`, `SI`） | L4 | `dendritic_swr` 勝過所有近期 CL 基線 | [EXPERIMENT_LOG_suite2_baselines.md](EXPERIMENT_LOG_suite2_baselines.md) |
| 2026-12-08 06:21 UTC | Suite 3（3-Seed 統計檢定） | L4 | `p < 0.009` 顯著超越全部基線 | [MULTISEED_SUMMARY_qwen35_0.8b.md](MULTISEED_SUMMARY_qwen35_0.8b.md) |
| 2026-12-08 08:19 UTC | Suite 4（`high_shift` 壓力基準） | L4 | 遺忘 `4.97%` vs `40.28%` LoRA（8.1× 降幅） | [EXPERIMENT_LOG_suite4_high_shift.md](EXPERIMENT_LOG_suite4_high_shift.md) |
| 2026-12-08 13:33 UTC | Suite 5（`Qwen3.5-2B` 縮放） | L4 | PPL **`12.9294`**, **`0.00%`** 遺忘, `8.144 GB` VRAM | [EXPERIMENT_LOG_qwen35_2b.md](EXPERIMENT_LOG_qwen35_2b.md) |
