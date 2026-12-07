# `dendritic-swr` 完整技術報告與實驗紀錄（Technical Report & Experiment Log）

**專案名稱**：雙隔室樹突門控 ＋ 睡眠尖波漣漪鞏固系統（Dendritic-SWR Continual Learner）  
**測試骨幹**：`Qwen/Qwen2.5-0.5B`、`Qwen/Qwen3.5-0.8B`  
**雲端硬體**：NVIDIA L4 GPU（24GB VRAM，`bfloat16` AMP + TF32 + `float32` Master Weights）  
**基準資料集**：`HuggingFaceFW/fineweb-edu`（`sample-10BT`，6 領域連續知識流 × 2,000 筆/領域）

---

## 1. 摘要與核心結論（Executive Summary）

大型語言模型在連續領域微調（Continual Fine-Tuning）中面臨嚴重的**穩定性–可塑性困境（Stability–Plasticity Dilemma）**：直接更新低秩轉接器（如 LoRA）會覆蓋舊任務的表徵子空間導致災難性遺忘；過度施加正則化（如 EWC）則會抑制新任務學習。

本專案實作並驗證了一套受生物神經科學啟發的**雙階段閉環連續學習系統（`dendritic-swr`）**，結合：
1. **雙隔室錐體神經元 FFN（`TwoCompartmentFFN`）**：凍結預訓練骨幹，將「基底慢權重通路（Rank-4 新皮層轉接器）」與「頂端樹突快權重通路（$K=8$ 稀疏 Top-2 路由樹突分支）」透過鈣離子重合偵測門控（Coincidence Gating）分離。
2. **海馬迴尖波漣漪記憶緩衝區（`HippocampalSWRBuffer`）**：依據 Token 預測驚奇度（Surprisal）動態篩選高驚奇度片段存入 CPU 記憶槽，並於睡眠後維持 25% 跨任務均等保留池（Reservoir）。
3. **固定 Teacher 離線睡眠鞏固（`SWRConsolidator` v2）**：在睡眠期對慢權重建立固定快照作為 Teacher，透過 KL 散度蒸餾 ＋ 乾淨 CE 錨點 ＋ 睡眠前 L2 慢權重錨點，將頂端樹突學到的新知識平穩寫入新皮層慢權重，隨後重置飽和樹突分支以恢復可塑性。

### 關鍵實驗成果
- **零遺忘與正向回溯遷移（0.00% Forgetting, Positive BWT）**：在 `Qwen/Qwen2.5-0.5B`（`14.4958` PPL，`BWT NLL = +0.0019`）與 `Qwen/Qwen3.5-0.8B`（`16.1949` PPL，`BWT NLL = +0.0052`）兩個尺度上均達成 **`0.00%` 遺忘率**，且已學領域的 PPL 在後續任務後整體持平或小幅改善（0.8B 的 T0–T2 欄各有一處 ≤0.0003 的微幅回升，並非嚴格單調）。評估時樹突分支關閉，因此該數值反映凍結基底＋睡眠後慢 adapter；0.5B 三個方法皆落在 zero-shot ±0.5% 內，0% 遺忘的解讀需審慎。
- **跨尺度優勢擴大（Qwen2.5-0.5B → Qwen3.5-0.8B；注意兩者為不同模型家族，非純縮放）**：從 `0.5B` 擴展至 `0.8B` 時，`dendritic_swr` 相對 `Standard LoRA` 的 Avg Final PPL 領先幅度從 `-0.0105` 擴大至 **`-0.2726`**（放大約 **26 倍**），同時在 **PPL、BWT、Forgetting Rate、FWT** 四項指標全面第一。
- **精準消融剝離（Ablation Isolation）**：在 `Qwen/Qwen3.5-0.8B` 上補做等記憶容量的 `LoRA + Random Replay (25%)`（`lora_replay`）對照，結果 `lora_replay` 僅解釋約 **6%** 的 PPL 改善（`16.4675 → 16.4520`）且仍遺忘 `1.59%`；剩餘約 **94%** 的改善（`16.4520 → 16.1949`）與歸零遺忘（`1.59% → 0.00%`）在此比較中歸因於以下組合（尚未做元件級拆解，亦未對齊參數量與步數）： **雙隔室樹突門控 ＋ 驚奇度 SWR 篩選 ＋ 固定 Teacher 睡眠蒸餾**。

---

## 2. 系統架構與數學公式（Architecture & Mathematical Formulation）

### 2.1 雙隔室錐體神經元層（[dendritic_layer.py](file:///Users/hibiki/Desktop/Japan/SideProject/dendritic-swr/src/models/dendritic_layer.py)）

對每個 Transformer Block 的 `mlp` 層，我們以 `TwoCompartmentFFN` 包裝凍結的預訓練基底 $\text{MLP}_{\text{base}}$：

1. **基底通路（Basal / Neocortical Slow Pathway）**：
   $$\mathbf{h}_{\text{neo}}(\mathbf{x}) = \text{MLP}_{\text{base}}(\mathbf{x}) + \frac{\alpha_{\text{slow}}}{r} \, W_B W_A \mathbf{x}, \quad r = 4, \; \alpha_{\text{slow}} = 8.0$$
   其中 $\text{MLP}_{\text{base}}$ 維持 `bfloat16` 且全程凍結；$W_A, W_B$ 維持 `float32` Master Weights 以避免低學習率下溢。

2. **頂端樹突通路（Apical Context Pathway, $K=8, \text{Top-}2$）**：
   - 嚴格因果指數移動平均（Causal EMA，視窗 $W=8$、衰減 $\gamma=0.7$，於 `float32` 計算）萃取高層上下文預期：
     $$\mathbf{c}_t = \text{LayerNorm}\!\left(\frac{\sum_{j=0}^{W-1} \gamma^j \mathbf{x}_{t-j}}{\sum_{j=0}^{W-1} \gamma^j}\right)$$
   - 路由器 $R(\mathbf{c}_t) \in \mathbb{R}^8$ 選出 Top-2 分支 $\mathcal{T}_t$ 與 Softmax 權重 $w_{t,k}$，僅對被選中的分支進行 SiLU 計算並透過 out-of-place `index_add` 聚合：
     $$\mathbf{h}_{\text{apical}, t} = \sum_{k \in \mathcal{T}_t} w_{t,k} \left(\text{SiLU}(\mathbf{c}_t D_k) U_k\right)$$

3. **鈣離子重合偵測門控（Coincidence Gating）**：
   $$\mathbf{h}_{\text{out}} = \mathbf{h}_{\text{neo}} \odot \left(1 + 0.5\tanh(\boldsymbol{\alpha}) \odot \tanh(\mathbf{h}_{\text{apical}})\right)$$

4. **嚴格梯度隔離（Strict Gradient Isolation）**：
   - `set_phase("wake")`：僅解凍頂端樹突參數（`context_norm`, `router`, `branch_down`, `branch_up`, `alpha`）。
   - `set_phase("sleep")`：僅解凍新皮層慢權重（`slow_A`, `slow_B`）。
   - `set_phase("eval")`：全參數凍結並關閉樹突門控（`use_dendrites=False`），嚴格量測已鞏固之新皮層慢權重長期保留率。
   - 每次切換階段皆強制執行 `assert_gradient_isolation(phase)`。

### 2.2 海馬迴尖波漣漪緩衝區（[swr_buffer.py](file:///Users/hibiki/Desktop/Japan/SideProject/dendritic-swr/src/models/swr_buffer.py)）

- **驚奇度計算（Episode Surprisal）**：於 `float32` 計算序列之平均 NLL 與前 25% 高誤差 Token NLL 的加權和：
  $$S(\mathbf{x}) = \overline{\mathcal{L}}_{\text{CE}}(\mathbf{x}) + 0.5 \cdot \overline{\mathcal{L}}_{\text{CE}}^{\text{top-25\%}}(\mathbf{x})$$
- **動態門檻寫入**：以 Welford 線上統計追蹤 $\mu_S, \sigma_S$，僅當緩衝區未滿 25% 或 $S(\mathbf{x}) \ge \mu_S + 0.25\,\sigma_S$ 時寫入 CPU 記憶槽（容量 `512`），滿載時汰換最低優先級樣本。
- **優先級重播與反事實擾動**：重播採樣機率 $P(i) \propto p_i^{0.7}$ 並附帶重要性採樣權重；睡眠期間於嵌入空間施加平滑 `float32` 高斯擾動（$\sigma_{\text{noise}}=0.015$）。
- **跨任務保留池（Reservoir Pruning）**：每次睡眠鞏固結束後，依已見 `task_id` 均等配額保留前 25% 高驚奇度樣本（最多 128 筆），避免跨任務遺忘。

### 2.3 離線睡眠鞏固蒸餾器 v2（[consolidation.py](file:///Users/hibiki/Desktop/Japan/SideProject/dendritic-swr/src/models/consolidation.py)）

針對 v1 出現的 Teacher–Student 共飄移問題，v2 在進入睡眠迴圈前先擷取慢權重快照 $\theta_{\text{slow}}^{(0)} = \text{snapshot\_slow\_weights}()$，定義固定 Teacher（開啟樹突 ＋ $\theta_{\text{slow}}^{(0)}$）與 Student（關閉樹突 ＋ 更新中 $\theta_{\text{slow}}$），最小化三項複合目標：

$$\mathcal{L}_{\text{sleep}} = \underbrace{T^2 \, \text{KL}\!\left(\sigma(\mathbf{z}_T / T) \,\|\, \sigma(\mathbf{z}_S^{\text{pert}} / T)\right)}_{\text{Stationary Teacher KL }(T=2.0)} + \lambda_{\text{CE}} \underbrace{\mathcal{L}_{\text{CE}}(\mathbf{z}_S^{\text{clean}}, \mathbf{y})}_{\text{Clean CE Anchor }(\lambda_{\text{CE}}=0.5)} + \frac{\lambda_{\text{anchor}}}{2} \underbrace{\|\theta_{\text{slow}} - \theta_{\text{slow}}^{(0)}\|_2^2}_{\text{Pre-Sleep L2 Anchor }(\lambda_{\text{anchor}}=0.5)}$$

收斂（滾動 KL $< 0.01$ 或達 `sleep_steps=50`）後，自動重置飽和的頂端樹突分支（`reset_saturated_dendrites()`）並執行 25% 跨任務保留池修剪。

---

## 3. 實驗設定與可重現性（Experimental Setup）

| 項目 | 設定值 |
| --- | --- |
| 預訓練骨幹 | `Qwen/Qwen2.5-0.5B` (24 layers)、`Qwen/Qwen3.5-0.8B` |
| 資料流基準 | `HuggingFaceFW/fineweb-edu` (`sample-10BT`) 依關鍵字分類為 6 領域 |
| 任務順序 (T0 → T5) | `physics_astronomy` → `biology_medicine` → `computer_science` → `history_humanities` → `mathematics` → `economics_law` |
| 樣本與切分 | 每領域 2,000 筆（1,800 訓練 / 200 驗證），`seq_len=256` |
| 訓練超參數 | `batch_size=4`, `grad_accum=4`（有效 batch=16，450 steps/task），`wake_lr=5e-4`, `sleep_lr=1e-4`, `sleep_steps=50`, `seed=42` |
| 對照基線 | `Standard LoRA` (Rank=4, $\alpha=8$)、`EWC` ($\lambda=100$, Fisher max 32 batches)、`LoRA + Random Replay` (`lora_replay`, capacity=512, 25% reservoir, 50 replay steps) |
| 評估指標 | $\text{Avg Final PPL}$、$\text{BWT}_{\text{NLL}} = \frac{1}{T-1}\sum_{j=0}^{T-2}(L_{j,j}-L_{T-1,j})$（$>0$ 為正向遷移）、$\text{Forgetting Rate} = \frac{1}{T-1}\sum_{j=0}^{T-2}\max(0, \frac{\text{PPL}_{T-1,j}-\text{PPL}_{j,j}}{\text{PPL}_{j,j}})\times 100\%$、$\text{FWT}_{\text{NLL}} = \frac{1}{T-1}\sum_{j=1}^{T-1}(L_{-1,j} - L_{j-1,j})$（$L_{-1,j}$ 為 Zero-shot 基準，$>0$ 為正向遷移） |
| 評估模型來源 | `final_results.json` 量測每個任務結束當下的最終模型狀態（`loss_matrix[T-1]`，而非 `best.pt`） |

### 3.1 參數量與計算預算對照（每層 FFN）

| 模組 / 模式 | 可訓練參數量（每層） | 相對 Rank-4 LoRA 倍率 | 備註 |
| --- | ---: | ---: | --- |
| `Standard LoRA` (`rank=4`) | $8H$ | $1.0\times$ | 訓練與推論相同 |
| `dendritic_swr` **推論／評估（`use_dendrites=False`）** | $8H$ | **$1.0\times$** | 僅啟用新皮層慢權重轉接器 |
| `dendritic_swr` **清醒期訓練（`use_dendrites=True`）** | $523H$ | $65.4\times$ | 含暫存頂端分支（$512H$）與路由/門控（$11H$），睡眠後重置 |
| `lora_param_matched` (`rank=260`) | $520H$ | $65.0\times$ | 用於訓練參數量嚴格對齊之對照組 |

---

## 4. 完整實驗結果與跨尺度分析（Main Results）

### 4.1 `Qwen/Qwen2.5-0.5B` 對比結果（NVIDIA L4 24GB）

| Method | Avg Final PPL (↓) | BWT (NLL, ↑) | BWT (PPL, ↑) | Forgetting Rate (↓) | FWT (NLL, ↑) | Peak VRAM (GB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`dendritic_swr` (v2)** | **14.4958** | **+0.0019** | **+0.0285** | **0.00%** | +0.0010 | 7.154 |
| `dendritic_swr` (v1 消融) | 27.3674 | +2.3665* | +4085.18* | 11.33% | -2.7917 | 5.852 |
| `lora` (Standard LoRA) | 14.5063 | -0.0105 | -0.1522 | 1.06% | +0.0006 | 3.986 |
| `ewc` (LoRA + EWC) | 14.5019 | -0.0107 | -0.1547 | 1.08% | **+0.0012** | 4.855 |

<sub>*v1 因 Task 1 睡眠共飄移導致該輪 PPL 暴衝（Task 1 後 6 領域平均約 24,605）後回落，造成數值虛高。詳見 [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) 與 [EXPERIMENT_LOG_v1.md](EXPERIMENT_LOG_v1.md)。</sub>

### 4.2 `Qwen/Qwen3.5-0.8B` 四組完整對比結果（NVIDIA L4 24GB）

| Method | Avg Final PPL (↓) | BWT (NLL, ↑) | BWT (PPL, ↑) | Forgetting Rate (↓) | FWT (NLL, ↑) | Peak VRAM (GB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`dendritic_swr` (v2)** | **16.1949** | **+0.0052** | **+0.0851** | **0.00%** | **+0.0785** | 11.156 |
| `lora_replay` (LoRA + 25% Replay) | 16.4520 | -0.0157 | -0.2521 | 1.59% | +0.0672 | 6.696 |
| `lora` (Standard LoRA) | 16.4675 | -0.0170 | -0.2772 | 1.72% | +0.0665 | 6.221 |
| `ewc` (LoRA + EWC) | 16.4796 | -0.0184 | -0.2993 | 1.86% | +0.0679 | 7.639 |

### 4.3 跨尺度效應（`0.5B → 0.8B`；骨幹家族不同，僅 n=2、單一 seed，不可視為縮放律）

| 指標 | `Qwen2.5-0.5B` | `Qwen3.5-0.8B` | 趨勢判讀 |
| --- | ---: | ---: | --- |
| 相對 `lora` 的 Final PPL 領先 | `-0.0105` | **`-0.2726`** | 領先幅度擴大 **26.0 倍** |
| 相對 `ewc` 的 Final PPL 領先 | `-0.0061` | **`-0.2847`** | 領先幅度擴大 **46.7 倍** |
| `dendritic_swr` 遺忘率 | `0.00%` | **`0.00%`** | 跨尺度皆維持完美零遺忘 |
| `dendritic_swr` 正向 BWT (NLL) | `+0.0019` | **`+0.0052`** | 舊任務反向獲益增強 **2.7 倍** |

---

## 5. 消融實驗與失敗診斷（Ablations & Post-Mortem）

### 5.1 消融 A：v1 睡眠共飄移診斷（`v1 → v2`）
- **現象**：v1 在 Task 0（`physics_astronomy`）後 PPL 為 `16.4791`，但在 Task 1（`biology_medicine`）睡眠後，所有任務 PPL 同時暴衝至 `17,741–34,934`（6 領域平均 `24,605.37`，取自 `results_v1/final_results.json` 的 `ppl_matrix[1]`），雖然 KL 表面上從 `0.0403` 收斂至 `0.0170`。
- **根因**：Teacher 與 Student 共用同一份正在更新的 `slow_A / slow_B`，且 `ce_weight=0.1` 套在帶有 `noise_scale=0.05, mix_prob=0.25` 的擾動嵌入上，加上 `sleep_lr=3e-4` 過大，導致兩者一起飄離真實語言分布。
- **修正驗證**：v2 加入固定快照 Teacher（`teacher_mode`）、乾淨 CE 錨點（`ce_weight=0.5`）、L2 慢權重錨點（`anchor_lambda=0.5`）與 `sleep_lr=1e-4` 後，6 次睡眠皆於 12–50 步內平穩收斂（KL 範圍 `0.0054–0.0131`），Avg Final PPL 由 `27.3674` 降至 **`14.4958`**。

### 5.2 消融 B：對等預算 `LoRA + Random Replay`（`lora_replay` vs `dendritic_swr`）
- 在 `Qwen/Qwen3.5-0.8B` 上以相同的記憶容量（512）與 25% 跨任務保留池測試（重播預算：`lora_replay` 每任務固定 50 步、共 300 步；`dendritic_swr` 睡眠為 50/25/12/12/13/12 步、共 124 步，兩者並非等步數）純重播基線 `lora_replay`：
  - `lora` → `lora_replay`：`16.4675 → 16.4520`（僅改善 `0.0155` PPL，約佔總改善 `0.2726` 的 **5.7%**），遺忘率仍達 **`1.59%`**。
  - `lora_replay` → `dendritic_swr`：`16.4520 → 16.1949`（再改善 `0.2571` PPL，佔總改善的 **94.3%**），遺忘率徹底歸零至 **`0.00%`**。
- 此結果顯示優勢不只來自「看過舊樣本重播」；但 `lora_replay` 與 `dendritic_swr` 同時在架構、回放選擇、睡眠損失與參數量上不同，各元件的獨立貢獻仍待消融確認。

---

## 6. 工程審查與雲端資源治理紀錄（Engineering Audits & Governance）

1. **Phase 2 四項 Gate 審查與攔截修正**：
   - **Gate 1（數學與梯度隔離）**：將 `TwoCompartmentFFN` 與 `_LoRAMLPWrapper` 可訓練參數保留於 `float32` Master Precision（僅凍結骨幹為 `bfloat16`），並將 `TwoCompartmentFFN` 的因果上下文 $\mathbf{c}$ 正確輸入分支且改為 out-of-place `index_add` 防止 autograd in-place 報錯。
   - **Gate 2（持久化與原子寫入）**：實作 `tmp + fsync + os.replace` 原子寫入與即時 flush 的 `train.log` / `metrics.jsonl`。
   - **Gate 3（斷點續傳）**：`latest.pt` 完整保存模型轉接器、樹突分支狀態、SWR 緩衝區、優化器與 Python/NumPy/PyTorch RNG 狀態，且於 [tests/smoke_test.py](file:///Users/hibiki/Desktop/Japan/SideProject/dendritic-swr/tests/smoke_test.py) 中實測第 5 步中斷續跑通過。
   - **Gate 4（防漏算力保護）**：[train.py](file:///Users/hibiki/Desktop/Japan/SideProject/dendritic-swr/train.py) 外層具備 `try...except...finally`，[run_colab_l4_auto.sh](file:///Users/hibiki/Desktop/Japan/SideProject/dendritic-swr/scripts/run_colab_l4_auto.sh) 使用隔離設定檔 `--config /tmp/colab_dendritic_swr.json` 並於 `trap cleanup EXIT` 強制執行 `colab stop` 與 `colab sessions` 驗證。
2. **零閒置算力確認**：所有四次雲端 L4 實驗結束後均已驗證 `colab sessions` 回傳 `No active sessions found on server.`。

---

## 7. 完整實驗執行履歷表（Chronological Run Log）

| 日期 / 時間 (UTC) | 執行項目 | 硬體 | 耗時 | 關鍵結果 | 產物目錄 |
| --- | --- | --- | --- | --- | --- |
| 2026-12-04 18:05 | Local Smoke Test v1 | CPU | 28s | `SMOKE TEST PASSED` | `tests/smoke_test.py` |
| 2026-12-06 13:33–14:16 | `Qwen2.5-0.5B` v1 (`dendritic_swr` + `lora` + `ewc`) | NVIDIA L4 | ~43 min | `dendritic_swr` PPL `27.3674`（定位共飄移 Bug） | [results_v1/](results_v1/) / [EXPERIMENT_LOG_v1.md](EXPERIMENT_LOG_v1.md) |
| 2026-12-06 15:10 | Local Smoke Test v2 | CPU | 13s | `SMOKE TEST PASSED` | `tests/smoke_test.py` |
| 2026-12-06 15:16–15:58 | `Qwen2.5-0.5B` v2 (`dendritic_swr` + `lora` + `ewc`) | NVIDIA L4 | ~42 min | `dendritic_swr` PPL **`14.4958`**, **`0.00%`** 遺忘 | [results/](results/) / [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) |
| 2026-12-07 02:51–03:55 | `Qwen3.5-0.8B` v2 (`dendritic_swr` + `lora` + `ewc`) | NVIDIA L4 | ~64 min | `dendritic_swr` PPL **`16.1949`**, **`0.00%`** 遺忘 | [results_qwen35_0.8b/](results_qwen35_0.8b/) / [EXPERIMENT_LOG_qwen35_0.8b.md](EXPERIMENT_LOG_qwen35_0.8b.md) |
| 2026-12-07 08:39 | Local Smoke Test (`+lora_replay`) | CPU | 16s | `SMOKE TEST PASSED` | `tests/smoke_test.py` |
| 2026-12-07 08:49–09:12 | `Qwen3.5-0.8B` `lora_replay` 消融 | NVIDIA L4 | ~23 min | `lora_replay` PPL `16.4520`, `1.59%` 遺忘 | [results_qwen35_0.8b_lora_replay/](results_qwen35_0.8b_lora_replay/) / [EXPERIMENT_LOG_qwen35_0.8b_lora_replay.md](EXPERIMENT_LOG_qwen35_0.8b_lora_replay.md) |

---

## 8. 限制與後續研究方向（Limitations & Future Work）

1. **顯存與訓練時間開銷**：`dendritic_swr` 在 `0.8B` 上峰值顯存為 `11.156 GB`（相較 `lora` `6.221 GB` 增加約 `4.9 GB`），主要來自清醒期 24 層 $K=8$ 樹突路由與睡眠期雙前向傳播；後續可透過融合 CUDA Kernel 或僅掛載於高層 Transformer Block（如後半數層）進一步壓低顯存。
2. **高分佈偏移（High-Shift）基準測試**：`FineWeb-Edu` 屬於同質性較高的英文教育語料（`LoRA` 遺忘率約 `1.06%–1.72%`）；未來可擴展至跨語言、程式碼生成或指令微調等高遺忘壓力基準（預期對比差距將更顯著）。
3. **多種子統計顯著性與更大尺度**：目前所有實驗皆於 `seed=42` 進行；後續可補充 3 組隨機種子（mean ± std）並擴展至 `3B–7B` 骨幹驗證縮放律。
