# 01 實驗理論與方法（dendritic-swr）

- 整理日期：2026-12-07
- 專案根目錄：`/Users/hibiki/Desktop/Japan/SideProject/dendritic-swr`（僅讀取程式碼，未修改任何專案檔案）
- 來源標註：
  - **[碼]** 程式碼檔案與行號（以本次讀取版本為準，git HEAD = `854d3ec`）
  - **[文件]** `README.md` / `REPORT.md` / `HANDOFF.md` / `AGENTS.md` 的敘述
  - **[結果]** `results*/final_results.json` 的數值（本次以 Python 重新計算核對）
  - **[推論]** 由程式碼或數值推得，未經實驗直接驗證
  - **[待文獻]** 需要外部文獻支撐的論點，本次未查證原文

---

## 0. 一句話摘要

在凍結的預訓練 LLM（Qwen2.5-0.5B / Qwen3.5-0.8B）的 FFN 中，加入「雙隔室」結構：
- **基底慢權重（neocortical slow adapter, rank 4）**：長期保存知識，只在睡眠階段更新。
- **頂端樹突分支（apical, K=8, Top-2 路由）**：清醒階段快速學習，以乘法門控（gating）調變基底輸出。
- **海馬式 SWR 緩衝區**：依 token 驚奇度（surprisal）挑選樣本入庫，睡眠時回放。
- **睡眠鞏固**：以「睡眠前慢權重快照」當固定 Teacher，用 KL 蒸餾把樹突學到的知識寫回慢權重，並加 CE 錨點與 L2 錨點。

在 6 領域連續 FineWeb-Edu 任務流上，主要指標是 Avg Final PPL、BWT、Forgetting Rate、FWT。

---

## 1. 研究問題與動機

### 1.1 研究問題（依程式與報告推得）
- **RQ1（穩定性–可塑性）**：如何在連續領域微調中，讓新領域能學、舊領域不被覆蓋？[文件] `REPORT.md` §1 第 12 行。
- **RQ2（機制歸因）**：觀察到的低遺忘來自哪個元件？報告以 `lora_replay` 消融宣稱約 94% 的改善來自「雙隔室 + 驚奇度 SWR + 固定 Teacher 蒸餾」組合。[文件] `REPORT.md` §5.2；[推論] 此歸因目前只做了一組對照，見 §5 的「未解決問題」。

### 1.2 災難性遺忘的問題設定
- 任務序列（T0→T5）：`physics_astronomy` → `biology_medicine` → `computer_science` → `history_humanities` → `mathematics` → `economics_law`。[碼] `src/data/stream_dataset.py` L15–22 (`DOMAINS`)；[文件] `REPORT.md` §3。
- 評估方式：每個任務訓練後，在**所有**任務的 eval 集上測 NLL，形成 T×T 的 loss matrix。[碼] `train.py` L469–482；`eval.py` L70–88。
- 這正是 GEM（Lopez-Paz & Ranzato 2017）定義的 BWT/FWT 框架的做法。[待文獻] 需引用其原文確認公式細節。

### 1.3 對 LLM 的特殊性
- 任務為**因果語言模型的下一 token 預測**（causal LM NLL），不是分類。[碼] `train.py` L50–63 (`_compute_causal_lm_loss`)。
- 指標為 perplexity 與 NLL 的差；FineWeb-Edu 為英文教育語料，領域之間的分布偏移較小（`REPORT.md` §8.2 自承 LoRA 遺忘僅 1.06%–1.72%）。[文件]

---

## 2. 核心機制：數學與張量形式

符號：輸入 MLP 的隱狀態 $\mathbf{x}\in\mathbb{R}^{B\times T\times H}$，$H$ 為 hidden size；本專案 `r=4`、`K=8`、`d_b=32`（`branch_dim`）。

### 2.1 雙隔室 FFN：`TwoCompartmentFFN`（`src/models/dendritic_layer.py`）

[碼] 類別定義 L170–298；`DendriticSWRModel` 把每層 `layer.mlp` 換成此模組，L386–399。

#### (a) 基底通路（basal / neocortical slow）
$$\mathbf{h}_{\text{neo}} = \text{MLP}_{\text{base}}(\mathbf{x}) + \frac{\alpha_{\text{slow}}}{r}\,W_B W_A \mathbf{x}, \qquad r=4,\ \alpha_{\text{slow}}=8$$
- 實作：`slow_A: H→4`、`slow_B: 4→H`、無 bias，`slow_scale = 8/4 = 2.0`。[碼] L206–210、L240–246。
- 初始化：`slow_A ~ N(0, (0.02/√H)²)`，`slow_B = 0`，故初始時 adapter 輸出為 0。[碼] L209–210。
- 數值：adapter 在 float32 計算，`h_neo` 再轉回基底 dtype。[碼] L243–246。
- `MLP_base` 凍結（`requires_grad=False`）。[碼] L192–193。

#### (b) 頂端樹突通路（apical, K=8, Top-2）
1. **因果 EMA 上下文**（window $W=8$，衰減 $\gamma=0.7$）：
   $$\tilde{\mathbf{c}}_t=\frac{\sum_{j=0}^{W-1}\gamma^j\mathbf{x}_{t-j}}{\sum_{j=0}^{W-1}\gamma^j},\qquad \mathbf{c}_t=\text{LayerNorm}(\tilde{\mathbf{c}}_t)$$
   - [碼] `_causal_ema` L147–167：左 pad `window-1` 後以 `start = window-1-k` 切片取 $\mathbf{x}_{t-k}$，權重 $\gamma^k$ 歸一化。權重計算在 float32。
   - 因果性：位置 $t$ 只用 $\le t$ 的 token（左 pad 不引入未來資訊）。[推論] 注意 `_causal_ema` 不使用 `attention_mask`；若 tokenizer 使用左 pad，pad 嵌入會進入前段 token 的 EMA。本專案 `stream_dataset.py` 未指定 `padding_side`（L204–210），實際使用的側別**未核對**。
   - LayerNorm：`context_norm`，L213、L252–253。

2. **路由**：$\mathbf{l}_t = R\,\mathbf{c}_t\in\mathbb{R}^{8}$；取 Top-2 索引 $\mathcal{T}_t$，權重 $w_{t,k}=\text{softmax}_{k\in\mathcal{T}_t}(l_{t,k})$。[碼] L214、L255–257。

3. **分支計算**（僅計算被選中的分支，`index_add` 聚合，避免 in-place 破壞 autograd）：
   $$\mathbf{h}_{\text{apical},t}=\sum_{k\in\mathcal{T}_t} w_{t,k}\,\big(\text{SiLU}(\mathbf{c}_t D_k)\,U_k\big)$$
   - $D_k\in\mathbb{R}^{H\times 32}$（`branch_down`），$U_k\in\mathbb{R}^{32\times H}$（`branch_up`）。[碼] L215–216、L264–287。
   - `branch_up` 初始化為 0，故初始 $\mathbf{h}_{\text{apical}}=0$。[碼] L216。

#### (c) 鈣離子重合偵測式門控（coincidence gating）
$$\mathbf{h}_{\text{out}} = \mathbf{h}_{\text{neo}}\odot\big(1+\underbrace{0.5\tanh(\boldsymbol{\alpha})}_{\in(-0.5,0.5)}\odot\tanh(\mathbf{h}_{\text{apical}})\big)$$
- $\boldsymbol\alpha\in\mathbb{R}^H$ 初始值 0.1。[碼] L218、L295–297。
- 有界設計：`tanh` 與 `0.5·tanh(α)` 使增益有界於 $(0.5, 1.5)$ 的乘數範圍。[推論] 增益為逐 channel 乘法，不是加法注入。
- **注意**：門控作用在 $\mathbf{h}_{\text{neo}}$（含 slow adapter），而非純基底輸出。[碼] L246、L297。

#### (d) 相位與梯度隔離（核心設計約束）
[碼] `DendriticSWRModel.set_phase` L423–445；`assert_gradient_isolation` L447–467。

| 相位 | 可訓練參數 | 樹突是否啟用 | 用途 |
| --- | --- | --- | --- |
| `wake` | `context_norm`, `router`, `branch_down`, `branch_up`, `alpha`（apical） | 是 | 清醒學習新領域 |
| `sleep` | `slow_A`, `slow_B`（slow） | 是（Teacher）／否（Student，見 §2.3） | 睡眠鞏固 |
| `eval` | 全部凍結 | **否** (`use_dendrites=False`) | 量測慢權重的長期保留 |

- 每次切換皆執行 `assert_gradient_isolation`，違反即拋 `AssertionError`。[碼] L423–467、`train.py` L250–251、L390–393、L472–473。
- [推論] 此設計把「快速可塑性」放在 apical、「長期保存」放在 slow，是 CLS 式分工的工程化實現。

#### (e) 樹突飽和重置
[碼] `reset_saturated_branches` L300–325；`reset_saturated_dendrites` L502–514。
- 飽和判定：`branch_usage[k] ≥ 0.15` 或 `‖branch_up[k]‖ ≥ 2.0`。
- 若無飽和分支，**強制重置使用率最高的 2 個分支**（L315–317）。[推論] 這代表每次睡眠後至少重置 2 個分支，屬於設計決定，論文需說明。
- 重置：`branch_down` 重新隨機、`branch_up` 歸零、使用計數歸零。[碼] L319–324。
- `branch_usage` 以 EMA（0.95/0.05）更新，只在 `self.training=True` 時更新。[碼] L289–292。
- [注意] 睡眠期間 `model.train()` 已被呼叫（`consolidation.py` L61），且 Teacher forward 也會經過 `TwoCompartmentFFN.forward` 的 `self.training` 分支，因此**睡眠的 Teacher 前向會改寫 `branch_usage`**。[推論] 這會影響睡眠後的重置判定，未在報告中提及；需以實驗確認其影響大小。

### 2.2 海馬 SWR 緩衝區：`HippocampalSWRBuffer`（`src/models/swr_buffer.py`）

#### (a) 驚奇度（episode surprisal）
$$S(\mathbf{x}) = \bar{\ell}(\mathbf{x}) + 0.5\cdot\overline{\ell}^{\text{top-25\%}}(\mathbf{x})$$
- $\ell_t$ 為逐 token NLL（已 mask），$\bar\ell$ 為序列平均，$\overline\ell^{\text{top-25\%}}$ 為前 $\lceil T/4\rceil$ 大損失的平均（`k = T//4`，最少 1）。[碼] L91–120，公式在 L119；`k` 在 L115。
- 注意：`top-k` 是在 `masked_loss` 上取，padding 位置的 0 也可能入選（若序列有效長度 < T/4）。[推論] 對 `padding="max_length"` 的短文件會稀釋 top-25% 的意義。影響程度未量化。

#### (b) 動態門檻（Welford 線上統計）
- 統計量：$\mu_S$、$\sigma_S$ 以 Welford 遞推維護。[碼] L78–89。
- 入庫規則：`admit = (len < warmup) or (S ≥ μ_S + 0.25·σ_S)`，`warmup = max(4, capacity//4) = 128`。[碼] L136、L143–145。
- 容量 512；滿載時以最低 priority 汰換（僅當新樣本 priority 較高才替換）。[碼] L158–162。
- 所有樣本（包含未入庫者）都會更新 Welford 統計。[碼] L146。

#### (c) 優先重播採樣與 IS 權重
- 採樣機率：$P(i)\propto p_i^{0.7}$，$p_i=\max(S_i,10^{-4})$。[碼] L169–180。
- IS 權重：$w_i=(1/(N P_i))^{0.5}$，再除以 batch 內最大值正規化。[碼] L195–196。
- [注意] IS 指數 0.5 在程式中硬編碼，文件 (`REPORT.md` §2.2) 未說明此數值。

#### (d) 反事實擾動（counterfactual perturbation）
$$\mathbf{e}' = \mathbf{e} + \sigma_{\text{noise}}\cdot \text{std}_{B,T}(\mathbf{e})\odot\boldsymbol\epsilon,\quad \boldsymbol\epsilon\sim\mathcal N(0,I),\ \sigma_{\text{noise}}=0.015$$
- std 沿 batch 與序列維度計算（逐 hidden dim），故擾動為**相對於嵌入標準差**的比例。[碼] L205–222，std 在 L214。
- 計算於 float32，再轉回原 dtype。[碼] L213、L222。
- `mix_prob=0.0`（睡眠呼叫時），即 mixup 分支關閉。[碼] `consolidation.py` L85–89。v1 曾使用 `mix_prob=0.25`，見 §5。[文件] `REPORT.md` §5.1。

#### (e) 跨任務保留池（reservoir pruning）
- 目標保留數 `target_keep = int(512 × 0.25) = 128`。
- 依 `task_id` 均分配額 `per_task = 128 // n_tasks`，每任務保留 priority 最高者；總數超標則全域取前 128。[碼] L54–76。
- 注意：`prune_to_reservoir` 不會把 `task_id` 的新舊作為權重，只做均分；舊任務樣本的 priority 不會被衰減。[推論]

### 2.3 睡眠鞏固：`SWRConsolidator`（`src/models/consolidation.py`）

超參數：`T=2.0`、`λ_CE=0.5`、`λ_anchor=0.5`、`kl_tol=0.01`、`σ_noise=0.015`、`max_grad_norm=0.5`、`keep_ratio=0.25`。[碼] L19–35、`train.py` L173–181。

#### (a) 固定快照 Teacher（v2 的核心修正）
- `frozen_slow = model.snapshot_slow_weights()`，於進入睡眠迴圈前擷取，之後不再變動。[碼] L64；`dendritic_layer.py` L481–486。
- Teacher 前向：`teacher_mode(frozen_slow)` ⇒ 樹突 ON（使用睡眠期不更新的 apical 參數），slow 權重用快照（`_override_slow`）。[碼] L95–101；`dendritic_layer.py` L488–500、L240–245。

#### (b) Student 前向
- `dendrites_enabled(False)`，使用當前可訓練的 `slow_A/slow_B`。[碼] L103–109。

#### (c) 三項損失
$$\mathcal{L}_{\text{sleep}}=\underbrace{T^2\,\mathrm{KL}\big(\sigma(\mathbf z_T/T)\,\|\,\sigma(\mathbf z_S^{\text{pert}}/T)\big)}_{\text{KL 蒸餾}}+\lambda_{\text{CE}}\underbrace{\mathrm{CE}(\mathbf z_S^{\text{clean}},\mathbf y)}_{\text{乾淨 CE 錨點}}+\frac{\lambda_{\text{anc}}}{2}\underbrace{\sum_\ell\big(\|W_A^{(\ell)}-W_A^{(\ell)}{}^{(0)}\|_F^2+\|W_B^{(\ell)}-W_B^{(\ell)}{}^{(0)}\|_F^2\big)}_{\text{睡眠前 L2 錨點}}$$
- KL 實作：`F.kl_div(log p_s, p_t)` 即 $\mathrm{KL}(p_t\|p_s)$，乘 $T^2$。[碼] L112–117。這是 Hinton et al. (2015) 的標準蒸餾形式。[待文獻]
- 序列層級：每 token KL 以 `attention_mask[:,1:]` 平均，再以 `weights`（IS 權重）加權後對 batch 取平均。[碼] L116–119。
- CE 錨點：使用**未擾動**的 `input_ids`、dendrites OFF，權重 `λ_CE=0.5`。[碼] L121–135。
- L2 錨點：對每層 `slow_A`, `slow_B` 與快照的平方差和，乘 `0.5·λ_anc`。[碼] L137–143。
- 總損失：L145。

#### (d) 優化與收斂
- 優化器：`AdamW(sleep_parameters, lr=1e-4, wd=0.01)`，`sleep_optimizer` 在整個方法執行期間保留（不重建）。[碼] `train.py` L166。
- 梯度裁剪 0.5（僅對 slow 參數）。[碼] L150。
- 早停：至少 `max(5, sleep_steps//4)` 步後，若最近 3 步 KL 平均 `< 0.01` 即停止；上限 `sleep_steps=50`。[碼] L70、L161–164。
- [推論] 收斂判據用的是 `kl_loss` 本身（含 IS 權重），不是 $\mathcal L_{\text{sleep}}$ 總損失。

#### (e) 睡眠後處理
1. `reset_saturated_dendrites()`（見 §2.1(e)）。[碼] L167。
2. `prune_to_reservoir(0.25)`（見 §2.2(e)）。[碼] L168。
3. 在 `train.py` 中重建 wake optimizer（清除 wake 動量），但保留 sleep optimizer。[碼] `train.py` L202–203。

### 2.4 清醒期訓練迴圈（`train.py`）
- 微批次：`batch_size=4`、`grad_accum=4`，有效 batch = 16。`step_in_task` 計微批次數，每任務 1800/4 = 450 微批次。[碼] `train.py` L247–324；[文件] `REPORT.md` §3。[推論] 每任務實際優化器更新約 113 次（450/4，最後一組不足 4 個亦會更新）。
- 損失：`CE(out.logits, input_ids)`，對 `scaler.scale(loss/grad_accum)` 反傳。[碼] L278–287。
- 清醒期 `clip_grad_norm_(wake_params, 1.0)`。[碼] L322。
- 清醒期 SWR 寫入：每個微批次計算 `surprisal` 並 `add_batch`。[碼] L290–300。清醒期**不做回放**，回放只在睡眠。

---

## 3. Baseline 清單與差異

### 3.1 方法比較表

| 方法 | 程式位置 | 可訓練參數（每層） | 清醒期 | 睡眠期 | 記憶/回放 | 遺忘控制手段 |
| --- | --- | --- | --- | --- | --- | --- |
| **`dendritic_swr`**（本研究） | `dendritic_layer.py` L170–298；`train.py` L163–181 | slow（rank 4，`H×4×2`）＋ apical（router + 8 分支 + ctx norm + α） | 更新 apical | KL 蒸餾（固定 Teacher）＋ CE ＋ L2 更新 slow | surprisal 過濾 SWR 緩衝，容量 512 | 相位隔離、固定快照、L2 錨點、樹突重置 |
| `lora`（Standard LoRA） | `baselines.py` L18–126；`train.py` L182–184 | LoRA rank 4 於 MLP（`H×4×2`） | 更新 LoRA | 無 | 無 | 無 |
| `ewc`（LoRA + EWC） | `baselines.py` L129–240；`train.py` L85–90 | 同 `lora` | 更新 LoRA ＋ EWC penalty | 任務結束算 Fisher（32 batch，EMA 0.5） | 無 | 二次懲罰 λ=100 |
| `lora_replay`（LoRA + 隨機回放） | `baselines.py` L243–318；`train.py` L185–189、L423–467 | 同 `lora` | 更新 LoRA，寫入隨機 reservoir | 50 步 CE 回放（sleep_lr=1e-4） | 均勻 reservoir 512，任務後保留 25% | 回放（無 surprisal 篩選、無蒸餾） |

### 3.2 `lora_replay` 與 `dendritic_swr` 的差異（做論文對照時必須列出）
[碼] 對照 `train.py` L423–467 與 L389–418 / `consolidation.py`。

| 面向 | `lora_replay` | `dendritic_swr` |
| --- | --- | --- |
| 寫入緩衝的判據 | 均勻隨機（reservoir sampling） | surprisal 門檻 μ+0.25σ ＋ 預熱 128 |
| 回放採樣 | 均勻 `rng.choices` | `p^0.7` 優先採樣 ＋ IS 權重 |
| 睡眠損失 | 純 CE（無 teacher） | KL（固定快照 Teacher）＋ CE ＋ L2 錨點 |
| 擾動 | 無 | 嵌入空間 σ=0.015 |
| 睡眠步數 | 固定 50 | 最多 50，KL 收斂即停 |
| 架構 | 單一 LoRA（MLP，rank 4） | 雙隔室（慢 rank 4 ＋ 8 分支 apical 門控） |
| 清醒期可訓練參數量 | 每層 `2·4·H` | 每層 apical `≈ 8H + 8·32·H·2 + 2H + H`（見 §4.4） |

### 3.3 `lora`/`ewc`/`lora_replay` 的一致性
- 三者共用 `StandardLoRABaseline`、同一 `wake_lr=5e-4`、同一 `AdamW(wd=0.01)`、同一梯度裁剪 1.0。[碼] `train.py` L163–189。
- 注意：`ewc` 的 penalty 在每個清醒步加入（`train.py` L282–285），而非睡眠時。[推論] 與 `lora` 比較時，EWC 的額外項在清醒期，不屬於睡眠。

---

## 4. 資料流與訓練設定

### 4.1 資料來源與切分
- 資料集：`HuggingFaceFW/fineweb-edu`，`name="sample-10BT"`，`split="train"`，`streaming=True`。[碼] `src/data/stream_dataset.py` L184–190。
- 分類方式：**關鍵字計數**（`_classify_domain`），每領域需 ≥2 個關鍵字命中，取分數最高者。[碼] L131–140。
  - [推論] 這是啟發式標籤，不是人工或分類器標註；同一篇文章可能涵蓋多領域，本方法只取最高分者。**論文需在 limitation 中說明**，並建議附上標籤品質抽樣檢查（本次未執行）。
  - 關鍵字清單見 L24 起（如 `quantum`、`photon` 屬物理，`medieval` 屬歷史等）。
- 過濾：文字長度 ≥200 字元；tokenizer 截斷 `max_length=256`、`padding="max_length"`；有效 token < 32 則丟棄。[碼] L192–215。
- 每領域取 2,000 筆（先到先得，掃描到全部滿為止）。[碼] L199–218。
- 切分：每領域 `rng.shuffle`（seed=42）後，前 10% 為 eval（200），其餘 1,800 為 train。[碼] L148、L223–234。
- 快取：`cache_dir/fineweb_6domains_2000_256_s42.pt`。[碼] L157。

[推論] 資料取「前 N 篇符合條件的文件」，是 streaming 的前綴子集，不是隨機抽樣，代表性受串流順序影響。
[推論] eval 集同時用於 `best.pt` 挑選（`avg_seen_ppl`，`train.py` L503–526）與報告數字（取自最後一列 loss matrix）。**報告的數字沒有使用獨立 test set**；但最終數字不依 best 挑選，所以選擇偏誤主要影響 `best.pt` 的意義，而非報告數字本身。[碼] `train.py` L571 `compute_cl_metrics(loss_matrix)` 使用的是 `loss_matrix` 全部列，最後一列是最後一個任務後的評估。

### 4.2 超參數（預設值與實際使用值）
[碼] `train.py` L586–603（`parse_args`）；實際值以 `scripts/run_colab_l4.sh` L42–53 為準。

| 參數 | 值 | 出處 |
| --- | --- | --- |
| `num_tasks` | 6 | `train.py` L590 |
| `samples_per_task` | 2000（train 1800 / eval 200） | L591；`stream_dataset.py` L148 |
| `seq_len` | 256 | L598 |
| `batch_size` | 4 | L596 |
| `grad_accum` | 4（有效 batch 16） | L597 |
| `wake_lr` | 5e-4（AdamW，wd 0.01） | L599、L165 |
| `sleep_lr` | 1e-4（AdamW，wd 0.01） | L600、L166 |
| `sleep_steps` | 50 | L594 |
| `buffer_capacity` | 512 | L595 |
| `save_steps` | 200（以微批次計） | L593 |
| `ewc_lambda` | 100 | L601 |
| `seed` | 42 | L602 |
| 清醒梯度裁剪 | 1.0 | `train.py` L322 |
| 睡眠梯度裁剪 | 0.5（dendritic_swr 於 `consolidation.py` L150；lora_replay 於 `train.py` L243） | |
| SWR `priority_alpha` | 0.7 | `train.py` L169 |
| SWR 驚奇度門檻 z | 0.25 | `train.py` L170 |
| 樹突 K / Top-k / branch_dim | 8 / 2 / 32 | `dendritic_layer.py` L182–184 |
| 慢 adapter rank / α | 4 / 8.0 | L185–186 |
| EMA 視窗 / 衰減 | 8 / 0.7 | L187–188 |
| 樹突飽和閾值 | usage 0.15、norm 2.0 | L300–305 |
| 睡眠 KL 溫度 / CE 權重 / L2 權重 | 2.0 / 0.5 / 0.5 | `train.py` L174–176 |
| KL 收斂閾值 | 0.01 | `train.py` L177 |
| 睡眠擾動 σ | 0.015 | `train.py` L178 |

- EWC：Fisher 每任務 32 batches，跨任務以 0.5/0.5 平均。[碼] `baselines.py` L161、L207。

### 4.3 精度、硬體、確定性
- 硬體：NVIDIA L4 24GB，`bfloat16` AMP（`get_amp_dtype` 偵測 bf16 支援）。[碼] `metrics.py` L79–85；`train.py` L615–621。
- TF32：`torch.backends.cuda.matmul.allow_tf32=True`、`cudnn.allow_tf32=True`。[碼] `train.py` L616–617。
- 可訓練權重為 float32 master（`TwoCompartmentFFN` 與 LoRA wrapper 內的 adapter 轉 float32 計算）。[碼] `dendritic_layer.py` L243–246、`baselines.py` L41–42；[文件] `REPORT.md` §6 Gate 1。
- 因果 EMA、SWR surprisal、KL、IS 權重皆 float32。[碼] `dendritic_layer.py` L152、`swr_buffer.py` L99–100、`consolidation.py` L113–114。
- 確定性：`set_deterministic_seed` 設定 Python/NumPy/Torch/CUDA 的 seed。[碼] `train.py` L42–47。**未設定** `torch.use_deterministic_algorithms(True)` 或 `cudnn.deterministic=True`（grep 確認）。[推論] 同 seed 的重跑不保證位元級相同；論文需說明，或補做重跑。
- 可重現性註記：所有報告數字皆為 `seed=42` 單次執行。[文件] `REPORT.md` §8.3。

### 4.4 參數量（推論，需以模型載入確認）
- 每層：
  - `lora` / `lora_replay` / `ewc`：`2·r·H = 8H` 參數（無 bias）。
  - `dendritic_swr` 慢 adapter：`2·r·H = 8H`。
  - `dendritic_swr` apical：`router(8H+8) + branch_down(8·H·32) + branch_up(8·32·H) + context_norm(2H) + α(H) = 8H + 8 + 512H + 2H + H = 523H + 8`。
- 以 `H=896`（Qwen2.5-0.5B 的 hidden size，[待確認] 需以 HF `config.json` 核對）計算：LoRA 每層 7,168；apical 每層 468,616；兩者比值約 **65 倍**。[推論] 總可訓練參數的差距很大，是混淆因子。
- `REPORT.md` 未報告任何可訓練參數量。**這是論文必須補上的對照資訊。**

---

## 5. 實驗結果與可信度（供論文引用的數值）

### 5.1 主結果（[結果] 本次以 JSON 重新核對）

| 模型 | 方法 | Avg Final PPL ↓ | BWT NLL ↑ | Forgetting % ↓ | FWT NLL ↑ | Peak VRAM GB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B | `dendritic_swr` | 14.4958 | +0.0019 | 0.00 | +0.0010 | 7.154 |
| Qwen2.5-0.5B | `lora` | 14.5063 | −0.0105 | 1.06 | +0.0006 | 3.986 |
| Qwen2.5-0.5B | `ewc` | 14.5019 | −0.0107 | 1.08 | +0.0012 | 4.855 |
| Qwen3.5-0.8B | `dendritic_swr` | 16.1949 | +0.0052 | 0.00 | +0.0785 | 11.156 |
| Qwen3.5-0.8B | `lora_replay` | 16.4520 | −0.0157 | 1.59 | +0.0672 | 6.696 |
| Qwen3.5-0.8B | `lora` | 16.4675 | −0.0170 | 1.72 | +0.0665 | 6.221 |
| Qwen3.5-0.8B | `ewc` | 16.4796 | −0.0184 | 1.86 | +0.0679 | 7.639 |

來源：`results/final_results.json`、`results_qwen35_0.8b/final_results.json`、`results_qwen35_0.8b_lora_replay/final_results.json`。

[結果] 重新計算的數字與 `REPORT.md` §4 一致。下列為本次核對的細節：
- Qwen3.5-0.8B `dendritic_swr` 第 0 任務（physics）的 loss 軌跡：`2.8095 → 2.7950 → 2.7919 → 2.7919 → 2.7922 → 2.7909`。
  - [結果] **並非嚴格單調**：第 3→4 步有 +0.0003 的微升。`REPORT.md` §1 寫「已學領域在後續任務後呈現單調改善」，嚴格來說應改為「大致不增、末值低於初值」。
- Qwen2.5-0.5B `dendritic_swr` 末列 loss 皆 ≤ 對角線（BWT>0）；Qwen3.5-0.8B `dendritic_swr` 末列同樣皆 ≤ 對角線。

### 5.2 指標定義（[碼] `src/utils/metrics.py`）
- Loss matrix：`loss_matrix[i][j]` = 完成任務 i 後，在任務 j 的 eval NLL。[碼] L16–25。
- Avg Final PPL：末列的 PPL 平均，PPL = exp(NLL)，NLL clamp 在 20。[碼] L11–13、L39–44。
- BWT（NLL）：$\frac{1}{T-1}\sum_{j<T-1}(L_{j,j}-L_{T-1,j})$。[碼] L46–49。正值表示後續學習反而改善舊任務。
- FWT（NLL）：$\frac{1}{T-1}\sum_{j\ge1}(L^{\text{zero}}_j - L_{j-1,j})$。[碼] L53–55。
- Forgetting Rate：$\frac{1}{T-1}\sum_{j<T-1}\max\!\big(0,\frac{\mathrm{PPL}_{T-1,j}-\mathrm{PPL}_{j,j}}{\mathrm{PPL}_{j,j}}\big)\times100\%$。[碼] L56–60。
  - [推論] **`max(0,·)` 會把所有「負遺忘（改善）」截為 0**。因此 `0.00%` 只代表「沒有任務變差」，不代表「沒有波動」；BWT 為未截斷版本，論文應同時報告兩者。
- Peak VRAM：`torch.cuda.max_memory_allocated`，以 GiB 計，但只計 allocated，不含 reserved。[碼] `metrics.py` L88–92。

### 5.3 評估時的樹突狀態（重要）
- 每次任務結束後的評估都在 `set_phase("eval")` 之後進行，`dendrites_enabled(False)`。[碼] `train.py` L470–481；`eval.py` L28、L39–43。
- 因此報告的所有 `dendritic_swr` 數字，**只測量「凍結基底 + 睡眠後的 slow adapter」**，不包含 apical 分支的貢獻。
- 零樣本基線（`zero_shot_losses`）也在 `use_dendrites=False` 下測量。[碼] `train.py` L222–228。
- `eval.py` 提供 `--use_dendrites` 旗標，但報告中**沒有**開啟樹突的評估結果。[文件] `REPORT.md` 未提及。
- [推論] 因此論文中「樹突門控提供保留能力」的敘述目前只能理解為「睡眠後慢權重保留知識」。清醒期樹突對即時 PPL 的貢獻未被量化。

### 5.4 v1 → v2 的變更（消融 A，多變數同時改動）
[文件] `REPORT.md` §5.1、`EXPERIMENT_LOG_v1.md`。

| 項目 | v1 | v2 |
| --- | --- | --- |
| Teacher | 與 Student 共用可更新的 slow 權重 | 睡眠前快照（固定） |
| CE 錨點 | `ce_weight=0.1` 施加於擾動嵌入 | `ce_weight=0.5` 施加於乾淨 `input_ids` |
| L2 錨點 | 無 | `anchor_lambda=0.5` |
| 睡眠 lr | 3e-4 | 1e-4 |
| 擾動 | `noise=0.05`, `mix_prob=0.25` | `noise=0.015`, `mix_prob=0.0` |

- [推論] v1→v2 同時改了 5 個變數，**無法歸因到單一修正**。報告的「根因」為 Teacher 共飄移，但其他四項的貢獻未單獨驗證。論文若要引用此消融，需明說為「多變數修正後的結果」。
- 另：v1 的 Avg Final PPL（27.3674）受 Task 1 睡眠後的暴衝（PPL 27,194）影響，數值不具代表性。[文件] `REPORT.md` §4.1 註解。

### 5.5 消融 B（`lora` → `lora_replay` → `dendritic_swr`）
[結果] 0.8B 的 PPL：`16.4675 → 16.4520 → 16.1949`。
- `lora → lora_replay`：Δ = −0.0155，占總改善 `16.4675→16.1949`（Δ = −0.2726）的 5.7%。
- `lora_replay → dendritic_swr`：Δ = −0.2571，占 94.3%。
- [推論] 這組對照**同時**改變了「架構（雙隔室）」「回放選擇（surprisal vs 均勻）」「睡眠損失（KL+Teacher vs CE）」「擾動」「可訓練參數量」。`REPORT.md` §5.2 把剩餘 94% 全歸於「雙隔室 + surprisal SWR + 固定 Teacher 蒸餾」的組合，但**沒有單獨拆解**各元件。

### 5.6 跨尺度比較
- 0.5B 與 0.8B 是**兩個不同骨幹**，各只跑一次，n=2 個點。[文件] `REPORT.md` §4.3 以「領先幅度擴大 26 倍」描述為「正縮放優勢」。[推論] 兩點無法支持「縮放律」或趨勢的統計推論。
- 差距量級：0.8B 上 `dendritic_swr` 與 `lora` 的 PPL 差為 0.27，且無多種子標準差。

---

## 6. 論文寫作：主張清單（需要的文獻類型）

> 標註說明：本節的「候選文獻」為作者（Claude）依既有知識列出，**本次未搜尋或查證原文**。投稿前需逐一打開原文確認年份、期刊、頁碼與主張內容。

### 6.1 主張清單

| # | 主張（論文中要寫的句子） | 專案內證據 | 需要的文獻類型 | 候選文獻（待查證） |
| --- | --- | --- | --- | --- |
| C1 | 持續學習的核心困境是穩定性–可塑性 | `REPORT.md` §1 | 綜述型持續學習文獻 | Mermillod et al. 2013（stability-plasticity）；De Lange et al. 2021 survey |
| C2 | 災難性遺忘是神經網路逐任務訓練的典型失敗模式 | 本研究 loss matrix | 原始論文 | McCloskey & Cohen 1989；French 1999 |
| C3 | 大腦以互補學習系統（海馬快學、新皮層慢學）避免遺忘 | 整體架構分工 | **神經科學理論原文**（必要） | McClelland, McNaughton & O'Reilly 1995（CLS）；Kumaran, Hassabis & McClelland 2016（CLS 更新版） |
| C4 | 睡眠期的海馬重播把記憶轉移到新皮層 | `SWRConsolidator`、睡眠階段 | 神經科學實證 | Diekelmann & Born 2010（睡眠記憶鞏固綜述）；Wilson & McNaughton 1994（重播） |
| C5 | 尖波漣漪（SWR）是海馬重播的時間壓縮事件 | `HippocampalSWRBuffer` 的命名與功能 | 神經科學實證 | Buzsáki 2015（SWR 綜述）；Girardeau & Zugaro 2011 |
| C6 | 皮質錐體神經元頂端樹突可做非線性整合與門控 | `TwoCompartmentFFN` 的 apical 分支 | 樹突計算原始文獻 | Larkum 2013（apical 整合）；Poirazi & Mel 2001 / Poirazi, Brannon & Mel 2003（點神經元 vs 兩層模型）；Poirazi & Papoutsi 2020（綜述） |
| C7 | 樹突可作為上下文門控 | 乘法門控公式 | 同 C6 ＋ 上下文依賴計算文獻 | Larkum 2013；Shai et al. 2015（錐體神經元的 sigmoid 乘法效應） |
| C8 | 稀疏 Top-k 路由可降低計算量 | `router` + Top-2 | MoE 原始文獻 | Shazeer et al. 2017（sparsely gated MoE）；Fedus et al. 2022（Switch Transformer） |
| C9 | LoRA 以低秩適配器微調大模型 | `StandardLoRABaseline` | 原始論文 | Hu et al. 2021/2022（LoRA，arXiv 2106.09685） |
| C10 | 經驗回放（重播舊樣本）可減少遺忘 | `lora_replay` | 原始論文 ＋ 綜述 | Chaudhry et al. 2019（tiny episodic memories）；Rolnick et al. 2019（experience replay） |
| C11 | 以 logit 蒸餾進行回放是更強的基線 | `dendritic_swr` 的 KL 蒸餾 ＋ 回放 | **必須引用並比較**的近鄰方法 | Buzzega et al. 2020（Dark Experience Replay）；Li & Hoiem 2017（LwF）；Rebuffi et al. 2017（iCaRL） |
| C12 | 知識蒸餾使用溫度化 softmax 的 KL | `consolidation.py` L112–119 | 原始論文 | Hinton, Vinyals & Dean 2015 |
| C13 | EWC 以 Fisher 對角近似保護重要權重 | `EWCBaseline` | 原始論文 | Kirkpatrick et al. 2017（PNAS） |
| C14 | 優先經驗回放（以 TD 誤差或重要性採樣） | `p^0.7` ＋ IS 權重 | 原始論文 | Schaul et al. 2016（PER） |
| C15 | 正則化/參數隔離方法（SI、MAS、PackNet 等）是另一條路 | Related work | 原始論文 | Zenke et al. 2017（SI）；Aljundi et al. 2018（MAS）；Mallya & Lazebnik 2018（PackNet） |
| C16 | 梯度式 BWT/FWT 指標的定義 | `metrics.py` | 原始論文 | Lopez-Paz & Ranzato 2017（GEM） |
| C17 | LLM 持續微調中會出現遺忘 | 基線遺忘 1%–2% 的觀察 | LLM 持續學習實證研究 | Luo et al. 2023（catastrophic forgetting in LLM continual fine-tuning，arXiv 2308.08747，需核實） |
| C18 | 骨幹模型規格（Qwen2.5-0.5B、Qwen3.5-0.8B） | `README.md`、`train.py` | 官方技術報告/模型卡 | Qwen2.5 Technical Report（arXiv 2412.15115）；Qwen3 Technical Report（arXiv 2505.09388）；**Qwen3.5 需查官方模型卡，不確定是否有論文** |
| C19 | 資料集特性（FineWeb-Edu） | `stream_dataset.py` | 資料集論文 | Penedo et al. 2024（FineWeb，arXiv 2406.17557，需核實） |
| C20 | 「雙隔室 + SWR」組合比單一元件更有效 | §5.5 消融 B | **本研究自身的消融**（需補做） | — |
| C21 | 本方法的 0% 遺忘優於 LoRA/EWC | §5.1 | 本研究自身實驗（需統計檢定） | — |


### 6.2 文獻類型彙整
- **神經科學理論**（C3、C4、C5）：需要 CLS、睡眠重播、SWR 的原始論文或綜述，用於動機段落，不應作為本方法有效性的證據。
- **樹突計算**（C6、C7）：需要 Larkum/Poirazi 系列原文。注意：本研究的 apical 門控是**工程近似**，不是生物模型，論文應明說。
- **持續學習方法**（C10–C16）：需要 related work 的原文，並且**必須與 Dark Experience Replay（C11）與 SI/MAS（C15）比較**，否則審稿人會質疑 baseline 太弱。
- **LLM 實證**（C17–C19）：需要模型與資料集的官方出處。

### 6.3 目前證據不足、論文不能直接宣稱的內容（推論）
1. 「0% 遺忘」受 `max(0,·)` 截斷影響，且只測慢權重（§5.2、§5.3）。
2. 「94% 改善來自雙隔室＋SWR＋Teacher」是多變數同時改動的結果，無單獨消融（§5.5）。
3. 只有單一 seed，無標準差或統計檢定（`REPORT.md` §8.3 自承）。
4. 0.5B/0.8B 兩點不足以談「縮放律」（§5.6）。
5. 參數量差距約 65 倍，未做「參數匹配」的對照（§4.4）。
6. 沒有與 DER、SI、MAS 等近鄰方法比較（§6.1 C11、C15）。
7. 資料領域標籤來自關鍵字啟發式，未驗證標籤品質（§4.1）。

---

## 7. 文件與程式碼之間的不一致（寫作前需修正或說明）

| 項目 | 文件說法 | 程式碼實際 | 出處 |
| --- | --- | --- | --- |
| 睡眠後 SWR 緩衝處理 | `HANDOFF.md` L12 寫「SWR buffer clear」 | `consolidation.py` L168 實際為 `prune_to_reservoir`（保留 25%），非清空 | `HANDOFF.md` L12；`consolidation.py` L168 |
| 「單調改善」 | `REPORT.md` §1 L21 寫「呈現單調改善」 | 0.8B 第 0 任務 loss 有一次 +0.0003 微升 | §5.1 本文件 |
| 樹突門控的評估 | `REPORT.md` 寫「嚴格量測已鞏固之新皮層慢權重」 | 正確，但報告未說明清醒期樹突未被量測 | `train.py` L470–481 |
| `--method all` | `README.md` 與 `run_colab_l4.sh` 使用 `--method all` | `all` 只跑 `dendritic_swr`、`lora`、`ewc`，**不含** `lora_replay` | `train.py` L648–650 |
| 清醒期回放 | `REPORT.md` 未說明 | 清醒期不回放，只在睡眠期回放（`lora_replay`）或蒸餾（`dendritic_swr`） | `train.py` L290–300、L423–467 |
| 睡眠 KL 收斂判據 | `REPORT.md` 寫「滾動 KL < 0.01」 | 判據為最近 3 步的 `kl_loss`（含 IS 權重），非總損失 | `consolidation.py` L161–164 |
| 樹突重置 | `REPORT.md` 寫「重置飽和分支」 | 若無飽和分支，強制重置 usage 最高的 2 個 | `dendritic_layer.py` L314–317 |
| 指標 | `REPORT.md` §3 寫 forgetting 公式 | 公式一致，但 `max(0,·)` 截斷未在報告中提及 | `metrics.py` L56–60 |

---

## 8. 未解決問題（需實驗或查證）

1. **Qwen3.5-0.8B 的 hidden size 與參數量**：本次未查證，需以 `config.json` 核對；§4.4 的 65 倍比值以 H=896 估算。
2. **`padding_side`**：Qwen tokenizer 的實際預設值未核對；影響 `_causal_ema` 是否在 pad 區段引入雜訊。
3. **清醒期樹突的實際貢獻**：需以 `eval.py --use_dendrites` 在 `dendritic_swr` checkpoint 上重新評估（本次未執行）。
4. **睡眠 Teacher 前向對 `branch_usage` 的影響**：需以實驗比較「睡眠期凍結 usage 統計」與現況的重置行為差異（§2.1(e)）。
5. **確定性**：未設定 `use_deterministic_algorithms`，同 seed 重跑結果可能不同。
6. **多 seed**：所有數字 n=1。
7. **關鍵字標籤品質**：未抽樣檢查。
8. **`lora_replay` 與 `dendritic_swr` 之間的元件消融**：需補做（例如：dendritic + 隨機回放、lora + surprisal 回放、lora + KL 蒸餾回放）。
9. **Dark Experience Replay 等近鄰基線**：尚未實作。
10. **文獻**：§6 所有候選文獻本次未打開原文，年份與主張需逐一核對。

---

## 9. 本次讀取的檔案清單（可重現）

- 文件：`README.md`、`REPORT.md`、`HANDOFF.md`、`AGENTS.md`
- 程式：`src/models/dendritic_layer.py`、`src/models/swr_buffer.py`、`src/models/consolidation.py`、`src/models/baselines.py`、`src/models/__init__.py`、`train.py`、`eval.py`
- 輔助讀取（為核對數字與資料流）：`src/utils/metrics.py`、`src/data/stream_dataset.py`、`src/utils/persistence.py`（僅取 `DEFAULT_DRIVE_DIR`）、`scripts/run_colab_l4.sh`、`scripts/colab_remote_runner.py`、`results*/final_results.json`
- 未讀取：`EXPERIMENT_LOG*.md`、`tests/smoke_test.py`、`results*/train.log`、`scripts/run_qwen35_0.8b_l4.sh`、`scripts/run_lora_replay_qwen35_l4.sh`（僅 grep 過 `run_colab_l4.sh`）。
- 網路查證：**未進行**（本次任務為專案內容整理，§6 文獻為待查證候選）。
