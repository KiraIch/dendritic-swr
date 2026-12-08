# dendritic-swr 實驗現況、過程與結果整理

- **整理日期**：2026-12-07（本機）
- **專案根目錄**：`/Users/hibiki/Desktop/Japan/SideProject/dendritic-swr`
- **來源範圍**：`EXPERIMENT_LOG*.md`、`REPORT.md`、`HANDOFF.md`、`results*/final_results.json`、`results*/metrics.jsonl`、`results*/train.log`、`git log`、`train.py`、`src/models/consolidation.py`、`scripts/*.sh`。未進行網路搜尋，所有結論皆來自本地檔案。
- **未修改專案程式碼、未 commit、未執行訓練或 smoke test**。
- **時間標記**：`train.log` 與 `EXPERIMENT_LOG*.md` 的 Generated 時間為 UTC（例：EXPERIMENT_LOG 的 Generated 14:16:37 UTC 與 train.log 結束時間 14:16:17 吻合）。`git log` 時間為 +0800。`ls` 顯示的檔案修改時間為本機時間（+0800）。
- **數值說明**：第 2 節的數值直接取自 `final_results.json` 欄位。標註「重算」者是我依 `ppl_matrix` / `loss_matrix` 重新計算後的結果，用來檢查 JSON 數值是否一致。標註「換算」者是我由 `train.log` 的 zero-shot loss 以 exp() 換算。

---

## 1. 各 run 時間線

| 代號 | 模型 | 結果目錄 | 日期（UTC） | 耗時 | 硬體 | 程式版本（git） | 方法 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v1 | `Qwen/Qwen2.5-0.5B` | `results_v1/` | 2026-12-06 13:33–14:16 | 約 43 分（train.log 首末行計算） | NVIDIA L4, bf16 AMP + TF32 | **無獨立 commit**。目前 git 最早的 commit `206cc4d` 已是 v2 程式碼；v1 程式碼未保留在 repo（推論：v1 是以 v2 程式覆寫後才提交） | `dendritic_swr`（v1 睡眠）、`lora`、`ewc` |
| v2 | `Qwen/Qwen2.5-0.5B` | `results/` | 2026-12-06 15:16–15:58 | 約 42 分 | NVIDIA L4 | `206cc4d` | `dendritic_swr`（v2）、`lora`、`ewc` |
| v2 | `Qwen/Qwen3.5-0.8B` | `results_qwen35_0.8b/` | 2026-12-07 02:51–03:55 | 約 64 分 | NVIDIA L4 | `206cc4d`（實作）、`56b7960`（結果提交） | `dendritic_swr`（v2）、`lora`、`ewc` |
| 消融 | `Qwen/Qwen3.5-0.8B` | `results_qwen35_0.8b_lora_replay/` | 2026-12-07 08:49–09:12 | 約 23 分 | NVIDIA L4 | `f45ee3f`（實作）、`dff342f`（結果提交） | `lora_replay`（LoRA + 25% reservoir 隨機重播） |

各 run 共同設定（來源：`REPORT.md` §3 與 `train.py` 預設參數；`train.log` 的 "Streaming ... 2000 samples x 6 domains (seq_len=256)" 與 task 名稱可交叉確認）：

- 資料：`HuggingFaceFW/fineweb-edu`（sample-10BT），6 個領域依序學習：`physics_astronomy` → `biology_medicine` → `computer_science` → `history_humanities` → `mathematics` → `economics_law`。每領域 2,000 筆。
- `seed=42`，`seq_len=256`，`batch_size=4`，`grad_accum=4`，`wake_lr=5e-4`，`sleep_lr=1e-4`，`sleep_steps=50`，`buffer_capacity=512`，`save_steps=200`（`train.py` 預設值已確認）。
- 每個 task 的 `step` 指 micro-batch：`train.log` 顯示 `step 200/450`、`450/450`，故每 task 450 個 micro-batch（約 1 epoch，1,800 訓練樣本 ÷ batch 4），經 grad_accum=4 約為 112 次 optimizer step。REPORT 寫「450 steps/task」與「effective batch 16」，兩者應改寫為「450 micro-batch（約 112 optimizer step）」以免混淆（推論，依 `train.py` L255–L314 的程式邏輯）。
- 注意：`REPORT.md` §3 寫的 1,800 train / 200 val 切分，本次未在 log 中確認。

### 1.1 `dendritic_swr` v2 睡眠鞏固遙測（`metrics.jsonl` 的 `sleep_consolidation` 事件）

睡眠早停規則（`src/models/consolidation.py` L70, L161–L165）：最少跑 `max(5, sleep_steps//4) = 12` 步；之後若最近 3 步 KL 平均 < 0.01 即停止。

**Qwen2.5-0.5B（v2，`results/metrics.jsonl`）**

| Task | 領域 | KL start | KL end | Steps run | Branches reset | Cleared | Reservoir 保留 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | physics_astronomy | 0.007741 | 0.006757 | 12 | 69 | 384 | 128 |
| 1 | biology_medicine | 0.006135 | 0.006680 | 12 | 77 | 384 | 128 |
| 2 | computer_science | 0.007013 | 0.006236 | 12 | 79 | 386 | 126 |
| 3 | history_humanities | 0.006189 | 0.005406 | 12 | 83 | 384 | 128 |
| 4 | mathematics | 0.008013 | 0.005622 | 12 | 82 | 387 | 125 |
| 5 | economics_law | 0.007646 | 0.006920 | 12 | 92 | 386 | 126 |

**Qwen3.5-0.8B（v2，`results_qwen35_0.8b/metrics.jsonl`）**

| Task | 領域 | KL start | KL end | Steps run | Branches reset | Cleared | Reservoir 保留 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | physics_astronomy | 0.090277 | 0.013061 | 50 | 64 | 384 | 128 |
| 1 | biology_medicine | 0.021642 | 0.010459 | 25 | 73 | 384 | 128 |
| 2 | computer_science | 0.011725 | 0.010364 | 12 | 67 | 386 | 126 |
| 3 | history_humanities | 0.010526 | 0.007560 | 12 | 78 | 384 | 128 |
| 4 | mathematics | 0.012464 | 0.008701 | 13 | 84 | 387 | 125 |
| 5 | economics_law | 0.010480 | 0.008042 | 12 | 79 | 386 | 126 |

**v1（Qwen2.5-0.5B，`results_v1/metrics.jsonl`）**

| Task | KL start | KL end | Steps | Branches reset | Cleared |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.007512 | 0.006320 | 12 | 69 | 512 |
| 1 | 0.040275 | 0.016978 | 47 | 77 | 512 |
| 2 | 1.431591 | 0.029973 | 50 | 87 | 512 |
| 3 | 1.591470 | 0.021354 | 39 | 83 | 133 |
| 4 | 2.037691 | 0.057851 | 50 | 78 | 508 |
| 5 | 2.238359 | 0.025728 | 50 | 80 | 140 |

解讀（推論）：Qwen2.5-0.5B v2 的每次睡眠 KL 起始值（0.006–0.008）在 0.01 收斂門檻以下，所以早停在最低 12 步即觸發。換言之，「收斂」在這裡代表 student 與 teacher 之間的 KL 一開始就很小，並不代表睡眠階段做了顯著的鞏固。這點與第 3.3 節的風險有關。

### 1.2 `lora_replay` 重播遙測（Qwen3.5-0.8B，`results_qwen35_0.8b_lora_replay/metrics.jsonl`）

每個 task 都固定執行 50 步重播（無早停）。replay loss 起訖：

| Task | Replay loss start → end | Cleared | Retained |
| ---: | --- | ---: | ---: |
| 2 | 2.8997 → 2.7918 | 386 | 126 |
| 3 | 2.7921 → 2.3695 | 386 | 126 |
| 4 | 2.6415 → 2.7511 | 388 | 124 |
| 5 | 2.6654 → 2.5042 | 386 | 126 |

（Task 0、1 未列出：本次讀取的 `train.log` 片段只涵蓋 Task 0 尾段與 Task 1 的 eval 行，未確認其 replay 事件；需完整檢查 `metrics.jsonl` 的 `replay_consolidation` 事件。）

---

## 2. 結果總表（直接取自 `final_results.json`）

### 2.1 四組主結果（欄位對應：`avg_final_ppl`、`bwt_nll`、`bwt_ppl`、`forgetting_rate_pct`、`fwt_nll`、`peak_vram_gb`）

**來源檔**：`results_v1/final_results.json`、`results/final_results.json`、`results_qwen35_0.8b/final_results.json`、`results_qwen35_0.8b_lora_replay/final_results.json`（欄位位於 `results.<method>.*`）。

**A. Qwen/Qwen2.5-0.5B**

| Run | Method | avg_final_loss | avg_final_ppl ↓ | bwt_nll ↑ | bwt_ppl ↑ | forgetting_rate_pct ↓ | fwt_nll ↑ | peak_vram_gb |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 (`results_v1/`) | dendritic_swr | 3.294937 | 27.3674 | +2.366513 | +4085.1806 | 11.3281 | −2.791667 | 5.8516 |
| v1 (`results_v1/`) | lora | 2.670380 | 14.5063 | −0.010527 | −0.1522 | 1.0589 | +0.000581 | 3.9864 |
| v1 (`results_v1/`) | ewc | 2.670024 | 14.5019 | −0.010712 | −0.1547 | 1.0776 | +0.001246 | 4.8551 |
| v2 (`results/`) | **dendritic_swr** | 2.669616 | **14.4958** | **+0.001931** | **+0.0285** | **0.0** | +0.000974 | 7.1545 |
| v2 (`results/`) | lora | 2.670380 | 14.5063 | −0.010527 | −0.1522 | 1.0589 | +0.000581 | 3.9864 |
| v2 (`results/`) | ewc | 2.670024 | 14.5019 | −0.010712 | −0.1547 | 1.0776 | +0.001246 | 4.8551 |

**B. Qwen/Qwen3.5-0.8B**

| Run | Method | avg_final_loss | avg_final_ppl ↓ | bwt_nll ↑ | bwt_ppl ↑ | forgetting_rate_pct ↓ | fwt_nll ↑ | peak_vram_gb |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v2 (`results_qwen35_0.8b/`) | **dendritic_swr** | 2.781150 | **16.1949** | **+0.005212** | **+0.0851** | **0.0** | **+0.078529** | 11.1564 |
| v2 (`results_qwen35_0.8b/`) | lora | 2.797898 | 16.4675 | −0.017003 | −0.2772 | 1.7164 | +0.066452 | 6.2210 |
| v2 (`results_qwen35_0.8b/`) | ewc | 2.798679 | 16.4796 | −0.018383 | −0.2993 | 1.8571 | +0.067920 | 7.6392 |
| 消融 (`results_qwen35_0.8b_lora_replay/`) | lora_replay | 2.797067 | 16.4520 | −0.015726 | −0.2521 | 1.5877 | +0.067247 | 6.6964 |

注意：`forgetting_rate_pct` 的 JSON 值由 `max(0, ·)` 計算，因此 dendritic 的 `0.0` 代表「所有舊任務的最終 PPL 皆低於其對角線 PPL」，不是「沒有任何遺忘的測量誤差」。

### 2.2 重算驗證（我以 matrix 重新計算，與 JSON 比對）

- `avg_final_ppl` = mean(`ppl_matrix[5]`)：全部 6 組與 JSON 相符（最大差 0.0001，為四捨五入）。
- `bwt_nll` = mean_{j<5}(`loss_matrix[j][j]` − `loss_matrix[5][j]`)：全部相符（例：0.5B dendritic v2 重算 +0.001931，JSON +0.001931）。
- `forgetting_rate_pct` = mean_{j<5} max(0, (PPL_5j − PPL_jj)/PPL_jj) × 100：全部相符（差 ≤ 0.0001，四捨五入）。
- 結論：JSON 內的核心指標與 matrix 一致，公式與 `REPORT.md` §3 所列相符。

### 2.3 各 task 最終 PPL（`ppl_matrix` 最後一列，即訓練完 T5 後）與 zero-shot 對照

zero-shot 換算方式：`train.log` 的 `Zero-shot baseline losses` 行（0.5B：`[2.7331, 2.4968, 2.7729, 2.746, 2.6238, 2.6657]`；0.8B：`[2.8824, 2.7176, 2.9501, 2.9725, 2.8357, 2.8599]`）取 exp()。此為我的換算值，不是 JSON 欄位。

| 模型 / 來源 | T0 phys | T1 bio | T2 cs | T3 hist | T4 math | T5 econ | 平均 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5B zero-shot（換算） | 15.3805 | 12.1436 | 16.0050 | 15.5802 | 13.7880 | 14.3780 | 14.5459 |
| 0.5B dendritic v2 | 15.3198 | 12.1122 | 15.9497 | 15.5318 | 13.7297 | 14.3314 | 14.4958 |
| 0.5B lora | 15.3921 | 12.1712 | 15.9526 | 15.5650 | 13.7185 | 14.2387 | 14.5063 |
| 0.5B ewc | 15.4088 | 12.1568 | 15.9526 | 15.5615 | 13.7172 | 14.2142 | 14.5019 |
| 0.8B zero-shot（換算） | 17.8571 | 15.1439 | 19.1079 | 19.5407 | 17.0423 | 17.4598 | 17.6920 |
| 0.8B dendritic v2 | 16.2961 | 13.8070 | 17.5625 | 17.9001 | 15.7196 | 15.8842 | 16.1949 |
| 0.8B lora | 16.7056 | 14.0687 | 17.8356 | 18.1727 | 16.0437 | 15.9787 | 16.4675 |
| 0.8B ewc | 16.7574 | 14.0732 | 17.8456 | 18.1320 | 16.0385 | 16.0311 | 16.4796 |
| 0.8B lora_replay | 16.7119 | 14.0766 | 17.7856 | 18.1098 | 15.9792 | 16.0488 | 16.4520 |

（平均欄 zero-shot 為我以換算 PPL 取平均；其餘平均值直接來自 JSON 的 `avg_final_ppl`。）

相對 zero-shot 的變化（重算）：
- 0.5B：dendritic v2 六個 task 皆比 zero-shot 低 0.26%–0.42%；lora 與 ewc 的變化方向不一致（例：T5 lora 14.2387 比 zero-shot 14.3780 低 0.97%，但 T0 lora 15.3921 比 zero-shot 15.3805 高 0.08%）。
- 0.8B：dendritic v2 六個 task 皆低於 zero-shot 7.8%–9.0%；lora 低 5.9%–8.5%；lora_replay 低 6.2%–8.1%（重算）。

---

## 3. 主要發現、模型間比較，以及與 REPORT.md 是否一致

### 3.1 已由 JSON 直接支持的發現

1. **Qwen2.5-0.5B（v2）**：dendritic_swr 的 `avg_final_ppl` 14.4958，lora 14.5063，ewc 14.5019。三者差距僅 0.07%（dendritic 相對 lora 為 −0.0105 PPL）。單 seed，未做統計檢定。
2. **Qwen3.5-0.8B（v2）**：dendritic_swr 16.1949，lora 16.4675，ewc 16.4796，lora_replay 16.4520。dendritic 相對 lora 為 −0.2726 PPL（約 1.7%）；相對 ewc 為 −0.2847。
3. **遺忘**：LoRA 與 EWC 的 `forgetting_rate_pct` 在 0.5B 為 1.06%–1.08%，在 0.8B 為 1.72%–1.86%；lora_replay 為 1.59%。dendritic 兩個尺度皆為 0.0（由 max(0,·) 所得）。
4. **消融 lora_replay**：在 0.8B 上，純重播把 lora 的 avg PPL 從 16.4675 改善到 16.4520（−0.0155），約為 dendritic 相對 lora 總改善（−0.2726）的 5.7%；剩下的 94.3%（−0.2571）來自 dendritic 版本（重算）。遺忘率從 1.72% 降到 1.59%（lora_replay），dendritic 為 0.0。
5. **v1 失敗**：v1 的 dendritic 在 Task 1 之後的 PPL 整列暴增（見 3.3）。v1 的 Forgetting 11.33%、BWT NLL +2.37 是由 blow-up 造成的假象，不應作為正向結果。

### 3.2 模型間比較（推論）

- **0.5B 的動態範圍極小**：三個方法的最終 PPL 皆在 zero-shot 的 ±0.5% 內（見 2.3）。因此 0.5B 上 dendritic「零遺忘」與「正向 BWT」之所以成立，比較可能是因為模型幾乎沒有被改動，而不是 dendritic 機制有效地保留了知識。這是推論，需以 dendrites-on 評估與 no-sleep 消融確認。
- **0.8B 的效果較明顯**：dendritic 相對 zero-shot 低 7.8%–9.0%，lora 低 5.9%–8.5%。兩者都有明顯學習，dendritic 在所有六個 task 上都略佳（以最終 PPL 比較）。
- **「尺度正縮放」的說法需保守**：0.5B 與 0.8B 不只差在參數量，還是不同模型家族（Qwen2.5 vs Qwen3.5），且 0.5B 與 0.8B 的 zero-shot baseline 差異也很大。因此 REPORT 的「跨尺度正縮放優勢」在嚴格意義上是「兩個不同骨幹之間的比較」，不是單純的 scaling 實驗。

### 3.3 與 REPORT.md 的一致性檢查

| REPORT 內容 | 檢查結果 |
| --- | --- |
| §1、§4.1、§4.2 所列 avg PPL、BWT、Forgetting、FWT 數值 | **一致**。所有數值與 JSON 相符（已重算）。 |
| §4.3 相對 lora 的領先 −0.0105 → −0.2726，放大 26.0 倍 | **一致**（0.2726 / 0.0105 = 25.96）。 |
| §4.3 相對 ewc 的領先 −0.0061 → −0.2847，放大 46.7 倍 | **一致**（0.2847 / 0.0061 = 46.7）。 |
| §5.2 lora_replay 佔總改善 5.7%，剩 94.3% | **一致**（重算 5.7%、94.3%）。 |
| §5.2 「**完全相同的** … 50 步重播預算」 | **不一致（需修正）**。`lora_replay` 每個 task 固定跑 50 步（`train.log` 各 task 皆有 replay 行，`replay_steps_run=50`）；dendritic v2 在 0.8B 的睡眠步數為 50, 25, 12, 12, 13, 12，合計 124 步；0.5B 每次 12 步。因此兩者的睡眠計算量並不相等，REPORT 的「等預算」描述不準確。 |
| §1、§4.2 「已學領域在後續任務後呈現單調改善」 | **部分不符**。0.5B dendritic 的對角與各欄皆單調下降；但 0.8B dendritic 的 T0 欄在 Task 3→4 由 16.3121 升至 16.3170，T1 欄在 Task 3→4 由 13.8346 升至 13.8440，T2 欄在 Task 2→3 由 17.5915 升至 17.5975。應改寫為「大致單調，偶有微小回升」。 |
| §5.1 v1 Task 1 之後「所有任務 PPL 平均 27,194.25」 | **無法由 JSON 重現（需修正）**。v1 `ppl_matrix[1]` 六個值的平均為 **24,605.37**（範圍 17,741.42–34,933.80）。§4.1 腳註寫的「暴衝至 27,194」同樣無法對應到 JSON 欄位。 |
| §5.1 v1 的超參數（`ce_weight=0.1`、`sleep_lr=3e-4`、`noise_scale=0.05`、`mix_prob=0.25`） | **無法從本 repo 驗證**。v1 程式碼未保留於 git（最早 commit `206cc4d` 已是 v2），v1 的 train.log 也未列出超參數。 |
| §5.1 v2 「6 次睡眠皆於 12–50 步內平穩收斂（KL 0.0054–0.0131）」 | **數值正確，但「收斂」的意義需說明**。KL 範圍（0.0054–0.0131）確實來自 `sleep_kl_end`；但對 0.5B 而言，`sleep_kl_start` 本來就 < 0.01，早停幾乎是立即觸發（見 1.1）。 |
| §2.1 Teacher 為固定快照、Student 關樹突 | **與程式碼一致**（`consolidation.py` L60–L96 的 `frozen_slow` 與 `teacher_mode`）。 |
| §3 eval 時 `use_dendrites=False` | **與程式碼一致**（`train.py` L472–L480）。 |
| §4.2 「dendritic 在 PPL、BWT、Forgetting、FWT 四項全面第一」（0.8B） | **一致**（16.1949、+0.0052、0.0、+0.0785 皆為該表最佳）。 |
| §6「所有四次雲端 L4 實驗結束後均已驗證 `colab sessions` … No active sessions」 | **無法從本地檔案驗證**（本地無 Colab CLI 輸出紀錄）。 |
| §7 各 run 時間與耗時（13:33–14:16 等） | **一致**（以 train.log 首末時間計算：v1 43 分、v2 0.5B 42 分、v2 0.8B 64 分、lora_replay 23 分）。 |
| §7 smoke test 的日期（2026-12-04 18:05、12-06 15:10、12-07 08:39） | **無法驗證**（本目錄內無 smoke test 日誌）。 |

### 3.4 最需要在論文前釐清的解釋性風險

1. **eval 時關閉樹突**（`use_dendrites=False`）：dendritic 的「清醒期學到的知識」在評估中完全不計入，評估的只有 slow weights 的狀態。如果睡眠只把很小的變化寫入 slow weights，評估結果會接近 zero-shot，此時「零遺忘」幾乎是必然的。目前沒有任何 dendrites-on 的評估來證明 wake 階段有效學習。
2. **0.5B 的 KL 起始值極小**（0.006–0.008）：student（關樹突、慢權重）與 teacher（開樹突）幾乎一致。這表示樹突分支的輸出幅度可能很小，或睡眠前後的差異很小。這是推論，需檢查 `alpha`、樹突輸出的範數與 gate 值（目前 log 未記錄）。
3. **計算量不對等**：dendritic 的睡眠是提早停止，lora_replay 固定 50 步；dendritic 的睡眠為 KL + CE + L2 三項損失，lora_replay 只有 CE。因此「positive BWT 只來自 SWR 機制」這個結論，還缺少更乾淨的消融。
4. **positive BWT 的可能來源（推論）**：睡眠期間的重播樣本來自 reservoir，它包含舊 task 的樣本；dendritic 的睡眠 loss 比 lora_replay 更能讓 slow weights 向舊任務收斂。這點目前無法與「重播本身」分開。
5. **單一 seed 與小差距**：0.5B 上 dendritic 與 lora 的差異只有 0.07%，沒有任何變異估計，不能宣稱統計上的優勢。

---

## 4. 失敗、修正與踩坑紀錄

| 時間 | 問題 | 現象（來源） | 處置 | 結果 |
| --- | --- | --- | --- | --- |
| 2026-12-06 v1 | Teacher 與 Student 共飄移（co-drift） | v1 `ppl_matrix[1]` 全列 17,741–34,934；`sleep_kl_start` 在 Task 2–5 為 1.43–2.24（`results_v1/metrics.jsonl`） | 依 REPORT §5.1 改為固定快照 teacher、CE 錨點 0.5、L2 錨點 0.5、`sleep_lr=1e-4`（程式碼：`train.py` L175–L178、`consolidation.py`） | v2 `avg_final_ppl` 27.3674 → 14.4958 |
| v1 | v1 的 `forgetting_rate` 與 `bwt_nll` 數字極端（11.33%、+2.37） | 由上述 blow-up 造成，非真實正向遷移 | 在 v2 與 REPORT 中標註為 v1 消融 | 不應用於論文 |
| v1 → v2 | v1 程式碼未保留於 git | `git log` 顯示 `206cc4d` 同時新增 v2 程式與 v1 結果 | 無法直接重現 v1 | 需在論文附錄說明，或補做 v1 的 tag |
| 2026-12-07 | `lora_replay` 加入 `f45ee3f` | 該 commit 修改了 `train.py`、`eval.py`、`baselines.py`、`metrics.py`；對 dendritic 路徑的修改僅限於 type hint 與 `ordered` 清單（已用 `git diff 206cc4d f45ee3f` 檢查） | 確認 dendritic 的計算路徑未變，v2 結果仍有效 | 無影響 |
| 2026-12-07 | 結果提交的 scripts 修正 | `f405b81` 還原 `scripts/colab_remote_runner.py` 的 `TAR_PATH` | 修正 | 已合併 |
| 文件與腳本不一致 | `dendritic-swr/AGENTS.md` 規定 `colab session stop <id>` 與 `colab session list`；`scripts/run_colab_l4.sh` 使用 `colab stop -s` 與 `colab sessions` | 兩種語法不同 | 未確認哪一種符合目前安裝的 CLI 版本 | 需人工核對，避免 Colab 資源未釋放 |
| 文件與腳本 | `scripts/run_colab_l4_auto.sh` 的 `COLAB_CFG=/tmp/colab_dendritic_swr.json` | REPORT §6 提到 `trap cleanup EXIT` 與隔離設定檔；`/tmp` 屬於 AGENTS.md 所禁止的 ephemeral 路徑，但此處是設定檔而非 checkpoint，影響較小 | 僅記錄，未修改 | 無 |
| `best.pt` | 權重檔 3.5 MB–54 MB 留在工作目錄 | `.gitignore` 的 `*.pt` 已忽略（`git check-ignore` 確認） | 無 | 不會被 commit |
| 0.8B 睡眠 | Task 0 的睡眠用滿 50 步、KL 未收斂（0.0903 → 0.0131） | `metrics.jsonl` | 無，但說明 Task 0 的鞏固較重 | 需在論文中呈現睡眠步數分布 |

---

## 5. 目前完成度判斷

### 5.1 已完成（有 JSON、log、文件可以追溯）

- 主要方法的實作與 6-domain 連續學習流程（`train.py`、`src/models/*`）。
- 兩個骨幹（Qwen2.5-0.5B、Qwen3.5-0.8B）的四方法比較：`dendritic_swr`、`lora`、`ewc`（0.5B 以 v2 結果為準，0.8B 完整）。
- 0.8B 的 `lora_replay` 消融（一組）。
- v1 失敗的診斷與 v2 修正的記錄（EXPERIMENT_LOG_v1.md、REPORT §5.1）。
- 指標公式（BWT、Forgetting）與 JSON 數值一致（本次重算）。
- 斷點續傳與 atomic 寫入（`src/utils/persistence.py` L61–L70 的 tmp + os.replace；HANDOFF 宣稱 smoke test 通過，但本次未重跑，**未驗證**）。

### 5.2 缺漏：寫論文前還需要的實驗

| 優先 | 缺漏 | 目的 | 說明 |
| --- | --- | --- | --- |
| 1 | **dendrites-on 評估**（wake 後、睡眠前後各一次） | 證明清醒期樹突確實學到東西，且睡眠後的 slow weights 能保留 | 目前 eval 全部關閉樹突，無法區分「樹突學習」與「slow weights 幾乎沒動」 |
| 2 | **無睡眠（no-sleep）的 dendritic 消融** | 分離出睡眠鞏固的貢獻 | 目前沒有任何「dendritic 但不做 SWR 睡眠」的結果；這是 REPORT 最需要的一組對照 |
| 3 | **零訓練（zero-shot）列與 dendrites 的 PPL 列** 正式寫入結果表 | 讓 0.5B 的小差距有參照 | 目前 zero-shot 只在 train.log；REPORT 表格未納入 |
| 4 | **多 seed**（至少 3 個，建議 5 個；例如 42、43、44、45、46） | 估計變異、做統計檢定 | 目前全部 `seed=42`；0.5B 差異（0.07%）可能落在 seed 變異之內 |
| 5 | **統計檢定**：paired bootstrap 或 Wilcoxon（以 task × seed 或 eval sample 為單位），報告 95% CI | 讓「優於」的宣稱有依據 | 目前沒有任何 CI 或 p 值 |
| 6 | **元件消融**：(a) 隨機 buffer（無驚奇度篩選）、(b) 無固定 teacher（v1 式共飄移）、(c) 無 CE 錨點、(d) 無 L2 錨點、(e) 無樹突（即 lora + 同樣睡眠） | 分離各機制的貢獻 | 目前只有 lora_replay 一組消融 |
| 7 | **預算對齊**：固定睡眠步數（例如全部 50 步）或以 FLOPs / wall-clock 對齊，並記錄每 run 的總耗時 | 修正 REPORT §5.2 的「等預算」描述 | dendritic 的睡眠為提早停止，lora_replay 固定 50 步；目前未記錄 wall-clock |
| 8 | **參數量對齊的 LoRA baseline**（例如 rank 較高的 LoRA，或與 dendritic 同參數量） | 排除「多參數」的解釋 | dendritic 新增 K=8 分支與路由，參數量未列於結果 |
| 9 | **樹突機制診斷**：`alpha` 數值、樹突輸出範數、gate 值分布、Top-2 路由使用頻率 | 檢查 dendritic 路徑是否實際啟用（見 3.4-2） | 目前 log 未記錄 |
| 10 | **更強的遺忘壓力基準**（REPORT §8 已自列） | LoRA 在 FineWeb-Edu 上的遺忘只有 1–2%，難以顯示保留機制的優勢 | 例如跨語言、程式碼、指令微調的序列 |
| 11 | **至少 1–2 個近期持續學習 PEFT 基線**（如 O-LoRA、InfLoRA 等，需以一手論文確認） | 審稿人常要求 | 目前只有 LoRA、EWC、Random Replay；這是我的建議，尚未查證各方法的細節 |
| 12 | **1 個 dendritic 消融的 0.5B 與 0.8B 同步版本** | 讓跨尺度比較有可比性 | 目前 0.5B 只有 v2 的 dendritic，沒有 lora_replay |
| 13 | **REPORT 的文字修正**（見 3.3） | 避免論文引用錯誤數字 | 包括 27,194、「完全相同的預算」、「單調改善」、「scaling」等措辭 |

### 5.3 專案規範（根 `AGENTS.md`）的檢查（需確認是否適用）

- 根規範要求「建模專案必含：行為數據 + 參數還原 + ≥2 個競爭模型比較（AIC/BIC/WAIC/LOO）」。本專案是 ML 持續學習而非認知建模，是否適用需由使用者確認；若適用，目前缺少參數還原與 AIC/BIC 類比較。
- 根規範要求「Benchmark 註明 M5 + MPS/CPU + 耗時」。本專案所有 benchmark 都在 NVIDIA L4 上執行，耗時只能由 train.log 推算，需在論文中以 L4 標註。
- 根規範要求「實驗必固定 seed」：所有 run 皆 `seed=42`，符合，但多 seed 尚缺（見 5.2）。

---

## 6. 未解決問題（需由使用者或後續實驗回答）

1. v1 的程式碼與超參數是否還保留在其他地方（如 Colab 工作目錄或本機備份）？若有，應補 tag 或附錄。
2. REPORT 中的 27,194.25 與 27,194 來源為何？JSON 無法重現，可能是另一個計算或手抄錯誤。
3. `final_results.json` 的數值是最後一個 task 的模型，還是 `best.pt`（以 `avg_seen_ppl` 選取，log 中有 "Saved new best.pt"）？若 best.pt 是以同一份 validation 選取，論文應說明，避免選擇偏差。（我未在 `train.py` 中確認最終寫入 JSON 使用哪一個模型。）
4. Colab 停止與查詢指令應以 `AGENTS.md` 的 `colab session stop/list` 為準，還是以 `scripts/` 的 `colab stop -s` / `colab sessions` 為準？需對照目前安裝的 CLI 版本。
5. REPORT 的 smoke test 紀錄（2026-12-04 18:05 等）與 HANDOFF 的 `py_compile` 結果，目前在本目錄內無對應 log。
6. FWT 的計算定義未在 REPORT 中寫明，需補上公式或引用 `src/utils/metrics.py` 的實作。

---

## 7. 產出檔案

- 本檔：`/Users/hibiki/Desktop/Japan/SideProject/dendritic-swr/notes/02_experiments_and_results.md`
- 未新增或修改其他檔案。未下載任何外部資料。
