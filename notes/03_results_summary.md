# dendritic-swr 結果彙整（截至 2026-12-08）

資料來源：各 `results_*/final_results.json`、`MULTISEED_SUMMARY_qwen35_0.8b.md`、`EXPERIMENT_LOG_suite*.md`。
所有 PPL 為 Avg Final PPL；遺忘為截斷後的 forgetting rate；**除 `dendritic_no_sleep` 外，所有 dendritic 變體的最終評估皆關閉樹突分支**（凍結基底＋睡眠後慢 adapter）；`dendritic_no_sleep` 以樹突開啟評估（`train.py:740` `eval_with_dendrites = method == "dendritic_no_sleep"`），故其與完整版的 PPL 差（16.362 對 16.195）是混淆比較，不能當作睡眠貢獻的證據。
`REPORT.md` 尚未更新為本彙整的內容。

## 1. 實驗總覽

| Suite | 內容 | 骨幹 | 基準 | Seed | 狀態 |
|---|---|---|---|---|---|
| v2 主實驗 | dendritic / lora / ewc；lora_replay 另跑 | Qwen2.5-0.5B；Qwen3.5-0.8B | FineWeb-Edu 6 域 | 42 | 完成 |
| Suite 1 | 元件消融＋對照 | Qwen3.5-0.8B | FineWeb-Edu | 42 | 完成 |
| Suite 2 | O-LoRA / DER / SI | Qwen3.5-0.8B | FineWeb-Edu | 42 | 完成 |
| Suite 3 | 多 seed | Qwen3.5-0.8B | FineWeb-Edu | 42 / 123 / 2026 | 完成（見註 1） |
| Suite 4 | 高遷移基準 | Qwen3.5-0.8B | high_shift（1000 樣本/任務） | 42 | 完成 |
| Suite 5 | 較大骨幹 | Qwen3.5-2B | FineWeb-Edu | 42 | 完成（僅 4 方法） |

## 2. Qwen3.5-0.8B、FineWeb-Edu、seed 42（主要比較）

| 方法 | PPL | 遺忘 % | BWT(NLL) |
|---|---:|---:|---:|
| dendritic_swr | 16.1949 | 0.00 | +0.0052 |
| dendritic_random_replay | 16.1745 | 0.02 | +0.0048 |
| dendritic_no_l2_anchor | 16.1833 | 0.00 | +0.0042 |
| dendritic_no_ce_anchor | 16.2232 | 0.02 | +0.0087 |
| dendritic_no_sleep | 16.3622 | 0.01 | +0.0035 |
| dendritic_no_frozen_teacher | 27.5235 | 28.09 | -0.2199 |
| si | 16.2706 | 1.03 | -0.0102 |
| der | 16.2727 | 1.28 | -0.0127 |
| o_lora | 16.4377 | 1.81 | -0.0179 |
| lora_replay | 16.4520 | 1.59 | -0.0157 |
| lora_kl_replay | 16.4606 | 1.89 | -0.0187 |
| lora | 16.4675 | 1.72 | -0.0170 |
| ewc | 16.4796 | 1.86 | -0.0184 |
| lora_surprisal_replay | 16.4887 | 1.62 | -0.0161 |
| lora_param_matched（12.78M 參數） | 16.5628 | 2.60 | -0.0257 |

dendritic 系列評估參數 196,608（與 LoRA 相同）。

## 3. 多 seed（Qwen3.5-0.8B，n=3，mean ± std）

| 方法 | PPL | 遺忘 % | 配對 t 檢定 p |
|---|---:|---:|---:|
| dendritic_swr | 16.249 ± 0.158 | 0.01 ± 0.01 | - |
| lora | 16.564 ± 0.205 | 1.96 ± 0.32 | 0.0087 |
| ewc | 16.549 ± 0.162 | 1.97 ± 0.11 | 0.0006 |
| lora_replay | 16.546 ± 0.174 | 1.79 ± 0.18 | 0.0044 |

各 seed dendritic PPL：42 → 16.195；123 → 16.428；2026 → 16.126。
註 1：摘要檔標題的「4 seeds」是輸入檔案數（seed 42 拆在 2 個檔案），實際每方法 3 個 seed（42/123/2026），標題待修正；n=3 的 t 檢定僅 2 個自由度，p 值需保守解讀。SI、DER、O-LoRA 與各消融尚無多 seed。

## 4. 高遷移基準 high_shift（Qwen3.5-0.8B，seed 42）

| 方法 | PPL | 遺忘 % | BWT(NLL) | FWT(NLL) |
|---|---:|---:|---:|---:|
| der | 11.9064 | 7.53 | -0.0724 | +0.0025 |
| dendritic_swr | 11.9317 | 4.97 | -0.0456 | +0.0398 |
| lora_replay | 12.2278 | 11.86 | -0.1117 | -0.0395 |
| si | 13.8479 | 36.42 | -0.3016 | -0.0579 |
| ewc | 14.1146 | 39.56 | -0.3219 | -0.0531 |
| lora | 14.2073 | 40.28 | -0.3289 | -0.0629 |
| o_lora | 14.7725 | 47.34 | -0.3734 | -0.0493 |

## 5. 較大骨幹（Qwen3.5-2B，FineWeb-Edu，seed 42）

| 方法 | PPL | 遺忘 % | BWT(NLL) | 評估參數 |
|---|---:|---:|---:|---:|
| dendritic_swr | 12.9294 | 0.00 | +0.0063 | 393,216 |
| ewc | 13.1028 | 1.75 | -0.0173 | 393,216 |
| lora_replay | 13.1369 | 1.65 | -0.0163 | 393,216 |
| lora | 13.1458 | 1.98 | -0.0195 | 393,216 |

Wall-clock：dendritic 3218.8 s，其餘 1364–1523 s（約 2.1–2.4 倍）。

## 5b. 樹突開啟評估（dendrites ON，最終模型）

來源：各 `final_results.json` 的 `dendritic_swr.dendrite_on_final_ppl`（`train.py:864`）；`wake_pre_sleep_ppls` 為各任務清醒訓練後、睡眠前以樹突開啟評估該任務的 PPL（`train.py:603-612`）。

| 設定 | OFF（主表） | ON | ON − OFF |
|---|---:|---:|---:|
| 0.8B seed 123 | 16.4278 | 16.4213 | -0.0065 |
| 0.8B seed 2026 | 16.1255 | 16.0967 | -0.0288 |
| 0.8B high_shift（seed 42） | 11.9317 | 12.0329 | **+0.1012** |
| 2B（seed 42） | 12.9294 | 12.9258 | -0.0036 |

- 0.8B seed 42 的主實驗不含 ON 欄位（較早版本），因此 ON 評估僅 2 個 seed。
- 解讀：除 high_shift 外 ON 與 OFF 差距 ≤0.03 PPL，表示「評估關閉樹突」沒有掩蓋明顯落差；但 high_shift 上 ON 較差（+0.10），並非一致的加分。這支持「睡眠後能力主要在慢權重」，但**不能單憑此證明清醒期可塑性被完整轉移**（需與睡眠前/後逐任務比較）。
- 清醒期可訓練參數 `trainable_params_wake`：0.8B 為 12,853,440、2B 為 25,706,688；評估（睡眠後）參數為 196,608 / 393,216。清醒階段參數量約為 LoRA 的 65 倍，與 `lora_param_matched`（12.78M）對照有意義，論文需明確揭露。

## 5c. 逐任務睡眠轉移（由 `final_results.json` 重算，僅 dendritic_swr，T1–T5）

定義：before = `ppl_matrix[t-1][t]`（訓練 Task t 前，樹突 OFF）；pre = `wake_pre_sleep_ppls[t]`（清醒後、睡眠前，樹突 ON）；post = `ppl_matrix[t][t]`（睡眠後，樹突 OFF）；保留比例 = (before−post)/(before−pre)。

| 設定 | 清醒期增益 before−pre（PPL） | 睡眠後保留比例 |
|---|---|---|
| high_shift（0.8B, s42） | 0.97–8.94 | 70.3% – 101.1% |
| FineWeb 0.8B s123 | 0.15–0.31 | 43.6% – 92.8% |
| FineWeb 0.8B s2026 | 0.17–0.33 | 31.4% – 84.0% |
| FineWeb 2B s42 | 0.14–0.24 | 30.6% – 63.4% |

- 全部 20 個任務點（4 組 × T1–T5）睡眠後 OFF 的 PPL 都優於訓練前（kept > 0），故為「部分到大部分轉移」，非「完整轉移」。
- FineWeb 上清醒期增益只有 0.14–0.33 PPL，與 seed 間變異同量級，單任務比例雜訊大；high_shift 的 >100% 出現在 T2、T3。
- 可寫：睡眠後保留了清醒期增益的相當部分；不可寫：完整轉移，或「差額是為換取 0% 遺忘所付的代價」（因果歸因尚無消融支持，需與 no_l2_anchor、no_ce_anchor 以同條件比較）。
- 「high_shift 殘留分支造成干擾」亦為推測，尚無證據。
- 缺 lora 在同任務點的 before→after 當對照，無法判斷轉移比例相對於普通 LoRA 是高或低。

## 6. 較早的結果（保留作紀錄）

- Qwen2.5-0.5B（seed 42）：dendritic 14.4958 / lora 14.5063 / ewc 14.5019；遺忘 0.00 / 1.06 / 1.08 %。三者落在 zero-shot ±0.5% 內，差距僅 0.07%，不具判別力。
- v1（Teacher/Student 共飄移）：dendritic 27.3674、遺忘 11.33%，不可用於論文；v1 程式碼未保留於 git。

## 7. 可下的結論與強度

| 主張 | 證據 | 強度 |
|---|---|---|
| 低遷移基準上 dendritic 遺忘 ≈0%，其他方法約 1–2.6% | 0.8B 三個 seed、2B 單 seed、消融皆一致 | 中（n=3，樹突關閉評估） |
| dendritic 的 PPL 優於 lora / ewc / lora_replay | 多 seed 配對檢定 p<0.01（n=3）；2B 方向一致 | 中 |
| 高遷移基準遺忘 5.0% 對 LoRA 40.3% | 單 seed | 弱到中 |
| 固定快照 Teacher 為穩定性的必要條件 | 移除後 PPL 27.5、遺忘 28%（單 seed，與 v1 失敗一致） | 中 |
| 睡眠階段有貢獻 | 無睡眠評估條件不同（樹突 ON vs OFF），無法比較 | 無（需以同條件重評估） |
| 優勢不來自參數量 | param-matched LoRA（12.8M）更差 | 中 |
| 優勢不來自回放本身（低遷移） | lora_replay / kl / surprisal 回放皆≈LoRA | 中 |
| 回放有益（高遷移） | lora_replay 遺忘 11.9% 對 40.3% | 弱到中 |

## 8. 需要降級或避免的說法

- **「零遺忘」**：僅限低遷移 FineWeb-Edu；高遷移基準為 4.97%。
- **「驚奇度 SWR 篩選有貢獻」**：Suite 1 中隨機回放（16.175）不輸完整版（16.195），差距在單 seed 雜訊內，目前無證據。
- **「L2 / CE 錨點必要」**：移除後差距在 ±0.03 PPL 內，無證據。
- **「勝過所有基線」**：對 SI / DER，低遷移 PPL 僅領先約 0.08；高遷移 DER 的 PPL 與 dendritic 相當（差 0.03，單 seed）。
- **「縮放律」**：模型家族不同（Qwen2.5 vs Qwen3.5）且 n 小；Qwen3.5 的 0.8B → 2B 才是同家族，但各僅單 seed。

## 9. 仍缺

1. ~~樹突開啟評估~~ 已有（見 §5b；僅 seed 123/2026、high_shift、2B）；尚缺 seed 42 的 0.8B 主實驗，以及逐任務睡眠前/後對照。
2. SI / DER / O-LoRA 與各消融的多 seed；high_shift 與 2B 的多 seed。
3. 更多 seed（建議 ≥5）以改善檢定力。
4. 2B 缺 SI / DER / O-LoRA 與消融。
5. 睡眠期 Teacher 前向是否改寫 `branch_usage`；tokenizer `padding_side`。
6. `final_results.json` 是否取自最終模型或 `best.pt`；FWT 定義需寫入報告。
7. 計算成本：2B 上 dendritic 約為 LoRA 類方法的 2.1–2.4 倍 wall-clock；0.8B 上完整 dendritic_swr 的 wall-clock：seed 123 = 1913.7 s（`final_results.json` 的 `wall_clock_sec`），seed 2026 ≈ 1915 s、seed 42 ≈ 1801 s（後兩者來自使用者提供的 train.log 時間差，未由我核對）；Suite 1 的 LoRA 類約 812–971 s。
8. 文獻：Qwen3.5 技術報告缺；7 篇付費文獻待取得（見 `papers/INDEX.md`）。
