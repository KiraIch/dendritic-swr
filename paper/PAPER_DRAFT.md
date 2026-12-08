# PAPER_DRAFT: Two-Compartment Dendritic Adapters with Stationary-Teacher Sleep Consolidation

**ChiaAn Lin** \*
Master Program for Health and Intelligent Medicine, National Taiwan University
\* Corresponding author: ntuhibiki@gmail.com
ORCID: https://orcid.org/0009-0008-2034-1781


> **Status: preprint skeleton (Research Square). Not submission-ready.**
> Markers: `[TODO: ...]` = missing content or evidence; `[CITE-NEEDED: ...]` = a reference that is not in `papers/references.bib` or cannot be verified from a primary source.
> Blockquotes headed "Drafting notes" are for the authors and must be removed before submission.

---

> **Drafting notes (remove before submission)**
>
> Source of truth: `notes/03_results_summary.md` (including §5b and §9), with values traced to `results*/final_results.json`. Where `REPORT.md` disagrees, this draft follows notes/03.
>
> Conflicts with `REPORT.md` and related files, now handled in this draft:
> 1. "Zero forgetting" / "0.00%" is written as "≈0% on low-shift FineWeb-Edu" only, with high_shift (4.97%) reported alongside it. The 0.00% values are clipped at zero by `max(0, ·)` (`src/utils/metrics.py` L56–60).
> 2. REPORT §4.5 and §1 claim the 2B result is "first on all metrics". In fact it is single-seed and compared only against 3 methods (SI, DER, O-LoRA and the ablations were not run at 2B).
> 3. REPORT §1 and §4.2 say the 0.5B-to-0.8B comparison is a "scaling" result. Qwen2.5 and Qwen3.5 are different model families, so no scaling law is claimed.
> 4. REPORT §5.2 calls the sleep budget "equal". It is not: `lora_replay` runs 50 replay steps per task; dendritic sleep stops early (0.8B: 50, 25, 12, 12, 13, 12 steps, per notes/02 §1.1).
> 5. REPORT's list of "unfinished" items includes the dendrites-ON evaluation. notes/03 §5b now provides it (0.8B seeds 123 and 2026, high_shift, 2B). It is partial: no seed-42 0.8B main run has an ON value.
> 6. REPORT §5.1 claims the teacher forward pass rewrites `branch_usage`. Current code guards this: `src/models/dendritic_layer.py` L289 updates usage only when `self.training and self._override_slow is None`, and the teacher sets `_override_slow` (L495). The no-frozen-teacher ablation (`freeze_teacher=False`) does not set it, so usage is updated there. **待確認**: confirm that the code version that produced the reported results contained this guard (git history not checked).
> 7. **New finding, not in REPORT or notes/03 §2:** `train.py` L740–751 sets `eval_with_dendrites = method == "dendritic_no_sleep"`. The Suite 1 `dendritic_no_sleep` row was therefore evaluated with dendrites ON, while every other dendritic row was evaluated with dendrites OFF. `results_suite1_ablations/train.log` confirms this ("[dendritic_no_sleep] Post-Task k eval (dendrites=True)"). The no-sleep comparison is confounded and is flagged in §6 below. notes/03's header claim that "all evaluations have dendrites OFF" does not hold for this row.
> 8. notes/01 cites line numbers from git HEAD `854d3ec`; current HEAD is `c4f9855`. All line references in this draft were re-checked against the current working tree on this date.
> 9. notes/01 §4.1 lists `padding_side` as unverified. The code sets `tokenizer.padding_side = "right"` (`src/data/stream_dataset.py` L183 and L359), which resolves the issue.
> 10. The 0.8B dendritic wall-clock is 1913.7 s for seed 123 (JSON `wall_clock_sec`). REPORT's 1801 s (seed 42) is from log timestamps and is not in the JSON. Not used in the tables.
> 11. Suite 3 header: the summary file's "4 seeds" label is an input-file count. There are 3 seeds (42, 123, 2026).

---

## Title candidates

1. **Two-Compartment Dendritic Adapters with Stationary-Teacher Sleep Consolidation for Continual Language-Model Adaptation: A Preliminary Study** (recommended; states the evidence level)
2. Decoupling Fast and Slow Adaptation in Frozen Language Models: Dendritic Gating and Sleep-Style Distillation for Continual Domain Pretraining
3. Sleep-Style Consolidation of Apical-Gated Adapters Reduces Forgetting Under Low Distribution Shift

> Drafting notes: avoid "brain-inspired" in the title. Mechanisms are engineering approximations of biology (see §3.5). Avoid "zero forgetting", "outperforms all baselines", and "scaling law".

---

## Abstract

Sequential adaptation of language models overwrites earlier domains, the stability–plasticity problem. We study a preliminary two-compartment design that augments a frozen MLP with (i) a rank-4 slow adapter (basal compartment), (ii) a bank of 8 gated apical branches with top-2 routing, trained during wake, (iii) a surprisal-gated replay buffer, and (iv) an end-of-task sleep phase that distills the wake-phase teacher into the slow adapter against a frozen pre-sleep snapshot. On a six-domain FineWeb-Edu stream with Qwen3.5-0.8B over three seeds, the method reached an average final perplexity of 16.25 ± 0.16 versus 16.56 ± 0.21 for LoRA (paired t-test on seeds, p = 0.0087, n = 3, 2 degrees of freedom; the method had the lowest perplexity in each of the three seeds, and with so few seeds this is an exploratory indication, not a confirmatory result). Average forgetting, clipped at zero, was 0.01 ± 0.01% versus 1.96 ± 0.32% for LoRA. Evaluation disabled the apical branches. On a higher-shift six-task benchmark (single seed), forgetting was 4.97% versus 40.28% for LoRA, but a DER baseline reached comparable perplexity (11.91 vs 11.93) with higher forgetting (7.53%). Single-seed ablations suggest the frozen-teacher snapshot is necessary, while surprisal-based replay selection showed no advantage over random replay.

> Drafting notes: about 200 words. Keep the seed count and statistical caveats in the abstract when the numbers change.


**Keywords:** continual learning; catastrophic forgetting; language models; parameter-efficient fine-tuning; replay; sleep consolidation

---

## 1 Introduction

Continual domain adaptation of pretrained language models is limited by the stability–plasticity dilemma: plasticity needed for new domains can overwrite the representations that earlier domains depend on [@mcclelland1995cls; @wang2023cl_survey]. Parameter-efficient methods such as LoRA [@hu2021lora] limit the size of each update but still forget under sequential training. Recent work quantifies forgetting in LLM continual fine-tuning [@luo2023forgetting] and surveys the LLM setting [@wu2024llmcl_survey; @zheng2024lifelong_survey; @yang2024foundation_survey].

We use the terms wake, sleep, basal and apical as engineering metaphors inspired by complementary-learning-systems and dendritic-computation work, and we make no claim about biological plausibility. We study a design in which the two sides of this trade-off are assigned to different parameter groups. A frozen backbone MLP is wrapped by:

- a **slow** rank-4 adapter (the basal or neocortical pathway), updated only during an offline sleep phase;
- an **apical** bank of 8 gated branches with top-2 routing, updated only during wake;
- a **hippocampal-style** buffer that admits high-surprisal sequences and replays them during sleep;
- a **sleep** step that distills the wake-phase model into the slow adapter with KL, a clean cross-entropy anchor and an L2 anchor, using a frozen snapshot of the pre-sleep slow weights as the teacher.

The complementary-learning-systems framing [@mcclelland1995cls; @kumaran2016cls] and the role of sharp-wave ripples and sleep in consolidation [@wilson1994reactivation; @buzsaki2015swr; @diekelmann2010sleep] motivate the design. Dendritic gating and apical integration [@poirazi2001capacity; @branco2010dendrite; @iyer2022dendrites; @pes2024ttfs] motivate the apical compartment. These are engineering approximations, not biological models.

**Contributions (scoped to the evidence):**

1. An implementation of the two-compartment adapter, the surprisal-gated buffer and the sleep distillation with a frozen teacher, with gradient-isolation assertions per phase (§3).
2. On a low-shift FineWeb-Edu stream (Qwen3.5-0.8B, n = 3 seeds), lower average final perplexity and lower forgetting than LoRA and EWC, with the paired-seed caveats stated in §5 and §7.
3. Single-seed ablations and baselines (SI, DER, O-LoRA) on the same stream, and a single-seed higher-shift benchmark on which the method's forgetting advantage over LoRA is large but its perplexity is comparable to DER.
4. A report of the evaluation mode (apical branches OFF) and of the wake-phase parameter count, which is about 65× the evaluation-phase count (§4.5, §6).

> 本節要補的內容 / 缺的證據
> - 研究問題的一段式陳述與動機來源（需在 §2 補足文獻脈絡）。
> - 對「穩定性–可塑性」的引用只用 bib 內既有 key；若要引用 Mermillod 2013 或 French 1999 等，需新增並查證（目前不在 bib）。
> - 缺：與 Dark Experience Replay、SI、MAS 的正式比較敘述（MAS 不在 bib，標 CITE-NEEDED）。
> - 缺：明確的「我們不主張」段落（見 §7）。

---

## 2 Related Work

**Parameter-efficient and regularization-based continual learning.** LoRA [@hu2021lora] adds low-rank updates to a frozen model. EWC [@kirkpatrick2017ewc] and Synaptic Intelligence [@zenke2017si] penalize changes to parameters judged important. Orthogonal-subspace LoRA variants [@wang2023olora] and InfLoRA [@liang2024inflora] constrain update directions. We include EWC, SI and O-LoRA as baselines. Memory Aware Synapses [@aljundi2018mas] and PackNet [@mallya2018packnet] are closely related and are not yet compared.

**Replay and distillation.** Experience replay [@rolnick2018er; @chaudhry2018agem] and generative or latent replay [@shin2017dgr; @hayes2019remind] reduce forgetting. Dark Experience Replay [@buzzega2020der] combines replay with logit matching and is a strong, simple baseline; we include a DER-style baseline (§4.3). iCaRL [@rebuffi2016icarl] uses exemplars with distillation in a class-incremental setting. Brain-inspired replay [@vandeven2020brain] and sleep-like unsupervised replay [@tadros2022sleep] are the closest sleep-based designs; a follow-up on sleep-inspired replay [@bazhenov2026sleep] is a 2026 arXiv preprint and has not been checked for peer-reviewed publication. Knowledge distillation with temperature-scaled KL follows Hinton et al. [@hinton2015distillation].

**Dendritic computation in continual learning.** Active dendrites and context-dependent gating have been used for multi-task and continual learning in spiking and rate networks [@iyer2022dendrites; @pes2024ttfs; @masse2018xdg]. Point-neuron and two-layer dendritic models [@poirazi2001capacity] and single-branch functional units [@branco2010dendrite] motivate the apical compartment. Our apical bank is a sparse top-2 routed mixture of small branches and is not a model of dendritic spiking. Routing follows sparse mixture-of-experts designs [@shazeer2017moe].

**LLM continual pretraining.** Continual pretraining with replay and learning-rate re-warming has been studied [@ke2023cpt; @ibrahim2024cpt]. Our setting is continual domain pretraining with next-token loss on a small number of domains, not instruction tuning [@scialom2022continual].

> 本節要補的內容 / 缺的證據
> - 缺：MAS、PackNet、LwF、PER（優先經驗回放）、MoE 原文的 bib 條目與查證（目前 bib 無）。
> - 缺：Hinton 2015 與 Shazeer 2017 原文 bib 條目。
> - 缺：Larkum 2013（apical integration）原文（目前 bib 無，只有 poirazi2001capacity 與 branco2010dendrite）。
> - 注意：bazhenov2026sleep 為 arXiv 預印本，若引用需註明未經同儕審查確認。

---

## 3 Method

### 3.1 Notation and overview

![Figure 1](figures/fig1_architecture.png)

**Figure 1.** Overview of the method. In wake, the apical bank is trained while the frozen MLP and the slow adapter stay fixed. At the end of each task, a sleep phase distills a frozen snapshot of the apical-ON model (teacher) into the slow adapter (student) using buffered sequences, with a cross-entropy anchor and an L2 anchor. Reported evaluations switch the apical branches off. Schematic drawn from the implementation in `src/models/`.

Let $\mathbf{x} \in \mathbb{R}^{B \times T \times H}$ be the input to the MLP of a transformer block. The backbone is frozen. Only the wrapper (`TwoCompartmentFFN`, `src/models/dendritic_layer.py` L170) is trained. Training alternates between a **wake** phase (apical parameters updated on the task stream), a **sleep** phase (slow parameters updated from buffered episodes), and an **eval** phase (all parameters frozen, apical branches disabled).

### 3.2 Basal compartment: frozen MLP plus slow adapter

$$
\mathbf{h}_{\text{neo}}(\mathbf{x}) = \mathrm{MLP}_{\text{base}}(\mathbf{x}) + \frac{\alpha_{\text{slow}}}{r}\,W_B W_A\,\mathbf{x}, \qquad r = 4,\ \alpha_{\text{slow}} = 8.
$$

The scale is $\alpha_{\text{slow}}/r = 2.0$ (`self.slow_scale`, L200). $W_A \in \mathbb{R}^{4 \times H}$ and $W_B \in \mathbb{R}^{H \times 4}$ have no bias. $W_B$ is zero-initialized so the adapter starts as the identity (L207–210). The adapter is computed in float32 and cast back to the backbone dtype (L243–246). The same structure (rank 4, alpha 8, wrapped around the MLP) is used by the LoRA baseline (`src/models/baselines.py` L18–45), so the slow adapter and the LoRA baseline have the same evaluation-time parameter count (196,608 for the 0.8B model; §4.5).

### 3.3 Apical compartment: causal context, top-2 routed branches, gate

**Causal context.** With window $W = 8$ and decay $\gamma = 0.7$,

$$
\tilde{\mathbf{c}}_t = \frac{\sum_{j=0}^{W-1} \gamma^{j}\,\mathbf{x}_{t-j}}{\sum_{j=0}^{W-1} \gamma^{j}}, \qquad \mathbf{c}_t = \mathrm{LayerNorm}(\tilde{\mathbf{c}}_t).
$$

`_causal_ema` (`src/models/dendritic_layer.py` L147–167) left-pads by $W-1$ and computes the weighted sum in float32. Position $t$ depends only on positions $\le t$. The tokenizer pads on the right (`src/data/stream_dataset.py` L183, L359), so right padding does not enter earlier positions. The EMA does not use `attention_mask`; padded positions inside a sequence are still summed (see §7).

**Routing.** Router logits $\ell_t = R\,\mathbf{c}_t \in \mathbb{R}^{K}$ with $K = 8$. The top-2 indices $\mathcal{T}_t$ are selected and their weights are a softmax over the two selected logits (L255–257).

**Branch output.** Each branch $k$ has $D_k \in \mathbb{R}^{H \times 32}$ and $U_k \in \mathbb{R}^{32 \times H}$, with $U_k$ zero-initialized (L215–218). The apical output is

$$
\mathbf{h}_{\text{apical},t} = \sum_{k \in \mathcal{T}_t} w_{t,k}\,\big(\mathrm{SiLU}(\mathbf{c}_t D_k)\,U_k\big).
$$

**Coincidence gate.** With $\alpha \in \mathbb{R}^H$ initialized to 0.1 (L218),

$$
\mathbf{h}_{\text{out}} = \mathbf{h}_{\text{neo}} \odot \Big(1 + \underbrace{0.5\tanh(\boldsymbol{\alpha})}_{\in (-0.5,\,0.5)} \odot \tanh(\mathbf{h}_{\text{apical}})\Big).
$$

The gate multiplies $\mathbf{h}_{\text{neo}}$, which includes the slow adapter (L294–297). It is a bounded per-channel multiplicative modulation, not additive injection.

**Usage statistics.** During training, a per-branch usage EMA $u_k \leftarrow 0.95\,u_k + 0.05\,f_k$, where $f_k$ is the fraction of tokens routed to $k$, is updated only when `self.training` and `_override_slow is None` (L289–292). The teacher pass in sleep sets `_override_slow`, so it does not update usage.

### 3.4 Phase-wise gradient isolation

`DendriticSWRModel.set_phase` (`src/models/dendritic_layer.py` L423–445) enables gradients only for the intended group, and `assert_gradient_isolation` (L447–467) raises an `AssertionError` on any violation.

**Table 1.** Training phases, trainable parameters and gradient isolation.

| Phase | Trainable | Dendrites in forward | Purpose |
| --- | --- | --- | --- |
| wake | apical (`context_norm`, `router`, `branch_down`, `branch_up`, `alpha`) | ON | learn the current domain |
| sleep | slow (`slow_A`, `slow_B`) | ON for teacher, OFF for student | consolidate |
| eval | none | **OFF** (`use_dendrites = False`) | measure retained slow-adapter behavior |

The training summary also logs a wake-phase evaluation with dendrites ON before sleep (`train.py` L603–612) and, at the end, a dendrites-ON evaluation of the final model (`dendrite_on_final_ppl`, `train.py` L856–868).

### 3.5 Surprisal-gated buffer

**Surprisal.** For each sequence, with per-token NLL $\ell_t$ (masked),

$$
S(\mathbf{x}) = \bar{\ell}(\mathbf{x}) + 0.5\cdot\overline{\ell}^{\,\text{top-25\%}}(\mathbf{x}),
$$

where $\overline{\ell}^{\,\text{top-25\%}}$ is the mean of the top $\max(1,\lfloor T/4\rfloor)$ masked losses (`src/models/swr_buffer.py` L92–120). Surprisal is computed under `no_grad`, in float32, and from the wake-phase logits (`train.py` L488).

**Admission.** Running mean and standard deviation of $S$ are kept with Welford updates over all samples, including rejected ones (L78–89, L146). A sample is admitted if the buffer has fewer than $\max(4, \text{capacity}/4) = 128$ items, or if $S \ge \mu_S + 0.25\,\sigma_S$ (L136–145). Capacity is 512. When full, the lowest-priority item is replaced only if the new priority is higher (L158–162).

**Replay sampling.** Sampling probability is $P(i) \propto p_i^{0.7}$ with $p_i = \max(S_i, 10^{-4})$, and importance weights $w_i = (1/(N P_i))^{0.5}$ normalized to a maximum of 1 (L169–196). The exponent 0.5 is hard-coded.

**Reservoir pruning.** After sleep, the buffer keeps $\lfloor 0.25 \times 512 \rfloor = 128$ items. The quota is split equally across task IDs, and the highest-priority items are kept (`prune_to_reservoir`, L54–76). Items are not cleared.

**Counterfactual perturbation.** During sleep, the input embeddings are perturbed as $\mathbf{e}' = \mathbf{e} + 0.015\cdot\mathrm{std}_{B,T}(\mathbf{e}) \odot \boldsymbol{\epsilon}$, with $\boldsymbol{\epsilon} \sim \mathcal{N}(0, I)$ (`src/models/swr_buffer.py` L205–222, `mix_prob = 0`).

### 3.6 Sleep: stationary-teacher distillation

Sleep runs only when the buffer is non-empty (`src/models/consolidation.py` L50–59). Before the loop, the slow weights are snapshotted as $\theta^{(0)}_{\text{slow}}$ (L66). The sleep loss for a batch is

$$
\mathcal{L}_{\text{sleep}} = \underbrace{T^2\,\mathrm{KL}\big(\sigma(\mathbf{z}_T/T)\,\|\,\sigma(\mathbf{z}_S^{\text{pert}}/T)\big)}_{\text{stationary-teacher KL}}
+ \lambda_{\text{CE}}\underbrace{\mathrm{CE}(\mathbf{z}_S^{\text{clean}}, \mathbf{y})}_{\text{clean CE anchor}}
+ \frac{\lambda_{\text{anc}}}{2}\underbrace{\|\theta_{\text{slow}} - \theta^{(0)}_{\text{slow}}\|_2^2}_{\text{pre-sleep L2 anchor}},
$$

with $T = 2$, $\lambda_{\text{CE}} = 0.5$ and $\lambda_{\text{anc}} = 0.5$.

- **Teacher.** Dendrites ON, slow weights replaced by the snapshot (`teacher_mode`, `src/models/dendritic_layer.py` L489–500; `consolidation.py` L106). Teacher forward runs under `no_grad`.
- **Student.** Dendrites OFF, current slow weights (`consolidation.py` L114).
- **KL.** `F.kl_div(log p_S, p_T)` is KL($p_T \| p_S$), scaled by $T^2$, averaged over non-padded positions, and weighted by the importance weights (L121–128).
- **CE anchor.** Unperturbed `input_ids`, dendrites OFF, weight 0.5 (L135–148).
- **L2 anchor.** Sum of squared differences of `slow_A` and `slow_B` to the snapshot, times $\lambda_{\text{anc}}/2$ (L150–157).
- **Optimization.** AdamW, learning rate $10^{-4}$, weight decay 0.01 (`train.py` L336); gradient clipping at 0.5 on slow parameters (`consolidation.py` L162).
- **Early stop.** Runs up to `sleep_steps = 50`. Stops once at least $\max(5, 50/4) = 12$ steps have run and the mean of the last three KL values is below 0.01 (L72, L171–174). The check uses the KL term, not the full loss.
- **After sleep.** Saturated branches are reset (usage $\ge 0.15$ or $\|U_k\| \ge 2.0$; if none, the top-2 by usage are reset), `dendritic_layer.py` L301–325. Then the reservoir is pruned (L177–178).

### 3.7 Wake training objective

The wake objective is next-token cross-entropy on the current domain (`_compute_causal_lm_loss`, `train.py` L89–103), with micro-batch size 4 and gradient accumulation 4 (effective batch 16). Learning rate is $5\times10^{-4}$ (AdamW, weight decay 0.01). Wake does not replay. Each domain runs 450 micro-batches (one pass over 1,800 training samples).

> 本節要補的內容 / 缺的證據
> - 缺：Figure 1（架構與 wake/sleep 流程圖）。
> - 已核對：wake 階段梯度裁剪 1.0（`train.py` L519，所有方法）；睡眠與重播步驟 0.5（L276、L676、L728）。
> - 缺：Welford 與 IS 指數 0.5 的設計說明，以及是否需要消融。
> - 缺：EMA 是否應使用 `attention_mask`（目前不使用；見 §7）。
> - 缺：Top-k surprisal 在序列有效長度 < T/4 時會納入 padding 位置（notes/01 §2.2(a) 推論，尚未量化）。
> - 缺：「剛開始時 `W_B = 0`、`U_k = 0`」的初始化對訓練曲線影響（可選）。

---

## 4 Experimental Setup

### 4.1 Backbones

**Table 2.** Backbones and the runs performed on each.

| Model | Role in this draft | Source |
| --- | --- | --- |
| `Qwen/Qwen3.5-0.8B` | main model; 3 seeds (42, 123, 2026); single-seed ablations and baselines | `--model_name Qwen/Qwen3.5-0.8B` override (`train.py` default is Qwen2.5-0.5B) |
| `Qwen/Qwen3.5-2B` | single seed (42), 4 methods only | results_qwen35_2b |
| `Qwen/Qwen2.5-0.5B` | early v2 run, single seed; not used for scaling claims | results/ |

From the local Hugging Face `config.json` files, Qwen3.5-0.8B has hidden size 1024, intermediate size 3584, 24 layers, 8 attention heads and vocabulary 248,320; Qwen3.5-2B has hidden size 2048, intermediate size 6144, 24 layers, 8 attention heads and the same vocabulary. The rank-4 LoRA count of 196,608 equals 24 × 8 × 1024, i.e. one rank-4 adapter pair per layer's MLP; the dendritic wake-phase count of 12,853,440 equals 24 × (523 × 1024 + 8). The 2B run used batch size 2 with gradient accumulation 8 (`run_suite5`), against the `train.py` defaults of 4 and 4, so the effective batch is 16 in both cases (micro-batch 2 × 8 versus 4 × 4). `run_colab_l4_auto.sh` passes batch size 4 and gradient accumulation 4 for all 0.8B runs; only the 2B suite overrides them. Qwen3.5 has no first-party technical report in our bibliography: [@qwen2026qwen35; @qwen2026qwen35_08b; @qwen2026qwen35_2b]. Qwen2.5 [@qwen2024qwen25] and Qwen3 [@qwen2025qwen3] are cited for their own models only. Qwen1 [@bai2023qwen] is not the model used.

### 4.2 Data streams

**FineWeb-Edu (low shift).** `HuggingFaceFW/fineweb-edu`, config `sample-10BT`, streamed (`src/data/stream_dataset.py` L184–190). Six domains are learned in order: physics/astronomy, biology/medicine, computer science, history/humanities, mathematics, economics/law. Documents shorter than 200 characters are dropped (L203–207). Each document is assigned to a domain by keyword counts (`_classify_domain`, ≥2 keyword hits, highest-scoring domain wins). Each domain receives 2,000 documents, taken in streaming order (a prefix, not a random sample). Within each domain the set is shuffled with seed 42, and the first 10% (200) is held out for evaluation; the remaining 1,800 train the model. Tokenization uses `max_length = 256` with right padding.

**Label audit (small, informal).** We streamed the first 4,000 documents of `sample-10BT` through the dataset-server API and applied the repository's `_classify_domain` rule (substring keyword counts, at least 2 hits, ties broken by domain order). Of the 4,000 documents, 1,323 received a label (about a third), distributed as biology/medicine 662, history/humanities 306, computer science 130, economics/law 115, physics/astronomy 90 and mathematics 20; the loader keeps scanning the stream until each domain has enough documents, so mathematics is filled from later documents. Among labeled documents, 726 (55%) have a best keyword score of exactly 2, 539 (41%) have a margin of at most one hit over the runner-up, and 92 (7%) tie at the top score. The rule matches substrings, so short keywords such as "rna", "dna", "cell" and "proof" also match inside unrelated words (for example "journal", "internal", "cellular", "waterproof"). Re-labeling the same 1,323 documents with whole-word matching leaves 823 (62%) unchanged, drops 444 (34%) below the two-hit threshold and relabels 56 (4%). One rater (an AI assistant, not a human domain expert) read 36 random labeled documents, six per domain, and judged about 25 (roughly 70%) to be clearly on topic; the off-topic ones included a document on radio art labeled physics, one on altitude definitions and one on social boundaries labeled biology, and a piece on Peirce's theory of signs labeled mathematics. This is a single-rater sample of 36 and is not a validated estimate. The domains should be described as keyword-defined topic buckets, not as clean subject classes. The reported forgetting and transfer results do not depend on label purity in a way we have tested, so we make no claim about that.
The loader also drops a document whose tokenized length (non-padding positions) is below 32 (`stream_dataset.py` L220–221, verified on the current tree).

**high_shift (high distribution shift).** Six tasks in sequence, 1,000 samples each, with a 100/900 eval/train split (`HIGH_SHIFT_SPECS`, `src/data/stream_dataset.py` L273–318; split at L398–400):

**Table 3.** High-shift task sequence and source datasets.

| Order | Task | Source dataset (HF id) | Config |
| --- | --- | --- | --- |
| 1 | Python code | `iamtarun/python_code_instructions_18k_alpaca` | default |
| 2 | Math | `openai/gsm8k` | `main` |
| 3 | Medical | `qiaojin/PubMedQA` | `pqa_artificial` |
| 4 | Finance | `gbharti/finance-alpaca` | default |
| 5 | Japanese Wikipedia | `wikimedia/wikipedia` | `20231101.ja` |
| 6 | German Wikipedia | `wikimedia/wikipedia` | `20231101.de` |

Texts shorter than 80 characters or with fewer than 24 non-padding tokens are skipped. Samples are taken from the head of each stream (not random). Each task is formatted with a per-source template (`formatter`, L274–317). Dataset licenses are listed in the Reproducibility section.

### 4.3 Baselines

**Table 4.** Baselines and their key settings.

| Name | Mechanism | Key settings (from code) |
| --- | --- | --- |
| `lora` | rank-4 LoRA on MLP, trained on every task | same structure as slow adapter; `baselines.py` L18–45 |
| `lora_replay` | LoRA plus 50 CE replay steps per task on a random reservoir | reservoir 512, keep 25%; `train.py` L659–685, L681 |
| `ewc` | LoRA plus diagonal-Fisher penalty | λ = 100 (`--ewc_lambda`) (Fisher from at most 32 batches, `train.py` L649; per-task Fisher is averaged 0.5/0.5 with the previous one, `baselines.py` L205–209) |
| `si` | LoRA plus Synaptic Intelligence penalty | λ = 1.0; damping 1e-3 (`baselines.py` L425, L440) |
| `o_lora` | LoRA with orthogonality penalty to previous task A-matrices | orth λ = 0.5 (`baselines.py` L341–359; `train.py` L476) |
| `der` | DER-style replay storing top-16 logits, loss 0.5·CE + 0.5·MSE on top-k logits | reservoir 512, `topk_logits=16` (`train.py` L702–733; `baselines.py` L471–530) |
| `lora_param_matched` | LoRA with rank 260 | 12,779,520 eval parameters, equal to the dendritic wake-phase scale (§4.5) |

DER here is a DER-style implementation, not the reference code of Buzzega et al. [@buzzega2020der]. The reference code targets image classification, so it does not apply directly to causal language modeling, and the differences below could move the result in either direction; non-interleaved replay may handicap DER, and a stronger DER would narrow our high-shift advantage. We therefore state comparisons against this DER-style baseline only. Differences from the reference: replay is not interleaved with wake training. After each task a short replay phase (`train.py` L702–731) runs, with loss 0.5 × CE + 0.5 × MSE on stored logits; the buffer stores only the top-16 logits per position (`DERReplayBuffer`, `topk_logits = 16`) rather than full logits; the buffer holds 512 sequences and is pruned to a reservoir between tasks; the 0.5/0.5 weights are fixed and were not tuned. Gradient clipping in replay phases is 0.5.

Ablations (Suite 1, single seed) remove or replace one component of the full method: `dendritic_random_replay` (random reservoir instead of surprisal), `dendritic_no_l2_anchor`, `dendritic_no_ce_anchor`, `dendritic_no_sleep`, `dendritic_no_frozen_teacher` (`freeze_teacher=False`, teacher shares the live slow weights), and `lora_surprisal_replay`, `lora_kl_replay`. See §6 for the `dendritic_no_sleep` evaluation-mode caveat.

### 4.4 Metrics

Let $L_{i,j}$ be the NLL on task $j$'s evaluation set after finishing task $i$ (`loss_matrix[i][j]`), $T$ the number of tasks, and $L^{\text{zs}}_j$ the zero-shot NLL on task $j$ before any training. Definitions (`src/utils/metrics.py` L16–76):

- **Avg Final PPL**: $\frac{1}{T}\sum_j \exp(\min(L_{T-1,j}, 20))$. The clamp at 20 is applied before `exp` (L11–13).
- **BWT (NLL)**: $\frac{1}{T-1}\sum_{j<T-1}(L_{j,j} - L_{T-1,j})$. Positive values mean later training improved earlier tasks (L47–49).
- **FWT (NLL)**: $\frac{1}{T-1}\sum_{j \ge 1}(L^{\text{zs}}_j - L_{j-1,j})$ (L53–55). This follows Lopez-Paz & Ranzato [@lopezpaz2017gem] (their Eq. 4, $\mathrm{FWT}=\frac{1}{T-1}\sum_{i=2}^{T}(R_{i-1,i}-\bar b_i)$, checked against the paper's PDF) with two adaptations. First, the matrix $R$ holds test accuracy in that paper, whereas we use negative NLL, so the sign is flipped and larger is still better. Second, their reference vector $\bar b$ is the performance of the model at random initialization, whereas $L^{\text{zs}}$ is the zero-shot loss of the pre-trained backbone. Our FWT therefore measures the benefit on a not-yet-seen task relative to the pre-trained model, and it is not directly comparable to FWT values reported with a random-initialization reference. The BWT definition above matches their Eq. 3 under the same sign convention.
- **Forgetting rate (%)**: $\frac{1}{T-1}\sum_{j<T-1}\max\!\big(0,\ \frac{\mathrm{PPL}_{T-1,j} - \mathrm{PPL}_{j,j}}{\mathrm{PPL}_{j,j}}\big) \times 100$ (L56–60).

**Important: forgetting is clipped at zero.** A value of 0.00% means that no earlier task ended worse than its own diagonal entry. It does not mean the loss was exactly unchanged; the unclipped BWT is reported next to it for this reason. Peak VRAM is `torch.cuda.max_memory_allocated` in GiB (`metrics.py` L88–92), so it counts allocated memory only.

**Evaluation mode.** After each task, the model is put in the eval phase with apical branches OFF (`train.py` L740–753). The reported numbers therefore measure the frozen base plus the post-sleep slow adapter, not the wake-phase apical branches. The only exception is `dendritic_no_sleep` (§6). Results are computed from the final row of the loss matrix (the model after the last task), not from `best.pt` (`train.py` L846, L1016). A separate dendrites-ON evaluation of the final model is reported as `dendrite_on_final_ppl` and in §5.2.

**Parameter counts.** Evaluation-phase parameters are reported as `trainable_params_eval` and wake-phase as `trainable_params_wake` in each `final_results.json`.

### 4.5 Seeds, precision and hardware

- **Seeds.** Main multi-seed comparison: 42, 123 and 2026 (n = 3). All other results: seed 42 only. The seed sets Python, NumPy and PyTorch RNGs (`train.py` L81–87) and the data shuffle (`stream_dataset.py` L230, L361).
- **Determinism.** `set_deterministic_seed` (`train.py` L81–86) seeds Python, NumPy and PyTorch (CPU and all CUDA devices) only. `torch.use_deterministic_algorithms` and `torch.backends.cudnn.deterministic` are not set anywhere in `train.py` or `src/` (grep on the current tree), and TF32 is enabled (`train.py` L925–926), so same-seed runs are not guaranteed to be bit-identical. A same-seed repeat has not been run; the seed-to-seed spread in §5.1 includes both seed and hardware nondeterminism only for different seeds.
- **Precision.** bfloat16 autocast on NVIDIA L4 (24 GB), TF32 matmul enabled, float32 master weights for trainable adapters (`get_amp_dtype`, `metrics.py` L79–85; TF32 flags at `train.py` L925–926, checked on the current tree).

### 4.6 Parameter budget

**Table 5.** Parameter budget: evaluation-phase versus wake-phase trainable parameters.

| Setting | Evaluation-phase params | Wake-phase (trainable) params | Source |
| --- | ---: | ---: | --- |
| Dendritic, Qwen3.5-0.8B | 196,608 | 12,853,440 | `trainable_params_eval/wake` (s123, s2026, high_shift JSON) |
| LoRA rank 4, Qwen3.5-0.8B | 196,608 | 196,608 | JSON |
| LoRA rank 260 (`lora_param_matched`) | 12,779,520 | 12,779,520 | `results_suite1_ablations` JSON |
| Dendritic, Qwen3.5-2B | 393,216 | 25,706,688 | `results_qwen35_2b` JSON |
| LoRA rank 4, Qwen3.5-2B | 393,216 | 393,216 | JSON |

**Parameter decomposition.** At hidden size H, one layer's apical module has 523H + 8 parameters: 8 branches × (H·32 + 32·H) = 512H, a router of 8H weights plus 8 biases, a context LayerNorm of 2H, and a per-channel gate of H. For H = 1,024 and 24 layers this gives 24 × (523 × 1,024 + 8) = 12,853,440. The slow adapter (rank 4, 2 × 4 × H = 8H per layer, 196,608 in total) is separate and is frozen during wake; it is the evaluation-phase count.

**Disclosure.** The wake-phase trainable parameter count of the dendritic model is about 65× that of rank-4 LoRA (12,853,440 / 196,608 = 65.4). The rank-260 LoRA baseline matches this order of magnitude (12,779,520). The evaluation-phase count is identical to LoRA, because apical branches are dropped at inference. Any claim about the source of the benefit must address this.

> 本節要補的內容 / 缺的證據
> - 已補：Qwen3.5-0.8B zero-shot 平均 PPL 17.69（六個任務 loss 為 2.8824, 2.7176, 2.9501, 2.9725, 2.8357, 2.8599，來源 `results_suite1_ablations/per_method/dendritic_no_sleep_train.log`，由我重算）；需在 §5.1 表加入 zero-shot 列時使用。
> - 已核對：FWT/BWT 與 Lopez-Paz 2017 Eq. 3–4（見 §4.4）；差異為 NLL 取代準確率、基準為預訓練 zero-shot 而非隨機初始化。
> - 缺：確定性重跑（同 seed 兩次）。
> - 缺：Fisher 批次數、EWC 細節的程式核對。
> - 缺：Research Square 所要求的資料來源授權聲明（§Data availability）。

---

## 5 Results

All table values come from the per-run `final_results.json` files listed under Reproducibility. n is the number of seeds; "single" means seed 42 only. BWT and FWT in §5.1 were recomputed from the per-seed JSON files.

### 5.1 Main comparison: Qwen3.5-0.8B, FineWeb-Edu, n = 3 seeds

**Table 6.** Main comparison, Qwen3.5-0.8B, FineWeb-Edu. Mean ± sample SD over seeds 42, 123 and 2026 (n = 3).

| Method | Avg Final PPL (↓) | Forgetting % (↓, clipped) | BWT, NLL (↑) | FWT, NLL (↑) | Paired t-test vs dendritic (2 df) |
| --- | ---: | ---: | ---: | ---: | --- |
| **Dendritic (this work)** | **16.25 ± 0.16** | **0.01 ± 0.01** | +0.0048 ± 0.0007 | +0.0796 ± 0.0010 | — |
| LoRA (rank 4) | 16.56 ± 0.21 | 1.96 ± 0.32 | −0.0194 ± 0.0031 | +0.0683 ± 0.0016 | t = −10.67, p = 0.0087 |
| EWC | 16.55 ± 0.16 | 1.97 ± 0.11 | −0.0195 ± 0.0011 | +0.0692 ± 0.0014 | t = −41.45, p = 0.0006 |
| LoRA + random replay | 16.55 ± 0.17 | 1.79 ± 0.18 | −0.0177 ± 0.0018 | +0.0690 ± 0.0017 | t = −15.10, p = 0.0044 |

Values are mean ± sample SD over seeds 42, 123 and 2026 (BWT and FWT recomputed from the per-seed `final_results.json` files and matching `MULTISEED_SUMMARY_qwen35_0.8b.md`).

Per-seed dendritic Avg Final PPL: 16.195 (seed 42), 16.428 (seed 123), 16.126 (seed 2026). Per-seed dendritic forgetting in the JSON: 0.00 (seed 42, clipped), 0.0221 (seed 123), 0.0028 (seed 2026). SD is the sample SD (ddof = 1; checked on the dendritic PPL values: 0.158).

**Interpretation.** Dendritic had the lowest PPL and the lowest forgetting in all three seeds. With n = 3, the paired t-test has 2 degrees of freedom, so p values are sensitive to seed-to-seed variance and should be read as a preliminary indication, not a settled result. With n = 3, a two-sided exact sign test cannot give p below 0.25 however consistent the direction is, so we report the 3/3 direction agreement as the more honest summary and do not treat the t-test p value as evidence on its own. The seed-123 and seed-2026 dendritic runs show nonzero forgetting (0.02% and 0.003%), so "≈0%" is the accurate description, not "zero".

> 本節要補的內容 / 缺的證據
> - 缺：n ≥ 5 seeds（建議，notes/03 §9 第 3 點）。
> - 缺：多 seed 的 dendrites-ON 評估（目前只有 seed 123、2026；見 §5.2）。
> - 缺：每 seed 的 wall-clock 比較表（僅 seed 123 有 JSON 值；seed 2026 約 1915 s 來自 log 時間差，未由 JSON 核對，notes/03 §9 第 7 點）。

### 5.2 Dendrites-ON evaluation (wake-phase apical branches included)

This table answers whether evaluating with apical branches OFF hides a gap. Values are from `dendrite_on_final_ppl` (final model, `train.py` L856–868) and `wake_pre_sleep_ppls` (per-task, pre-sleep, dendrites ON, `train.py` L603–612).

**Table 7.** Final perplexity with apical branches OFF (reported) versus ON.

| Setting | OFF (main, reported) | ON (final model) | ON − OFF |
| --- | ---: | ---: | ---: |
| 0.8B, seed 123, FineWeb | 16.4278 | 16.4213 | −0.0065 |
| 0.8B, seed 2026, FineWeb | 16.1255 | 16.0967 | −0.0288 |
| 0.8B, high_shift, seed 42 | 11.9317 | 12.0329 | **+0.1012** |
| 2B, seed 42, FineWeb | 12.9294 | 12.9258 | −0.0036 |

**Interpretation.** Apart from high_shift, ON and OFF differ by at most 0.03 PPL, so evaluating with apical branches OFF did not hide a clear gap on FineWeb. On high_shift, ON is worse by 0.10 PPL. This is not a consistent gain from the apical branches. The result supports the view that post-sleep ability resides mainly in the slow adapter. It does **not** show that the wake-phase plasticity was fully transferred, because that requires per-task pre-sleep and post-sleep comparisons. The seed-42 0.8B main run has no ON value (earlier code path), so the ON evidence comes from two seeds on FineWeb and one on high_shift.

#### 5.2.1 Per-task transfer from wake to sleep

For each task t = 1..5 we compare three values from the same run: *before* = PPL on task t before training on it (`ppl_matrix[t-1][t]`, apical OFF); *pre-sleep* = PPL after wake training, before sleep (`wake_pre_sleep_ppls[t]`, apical ON); *post-sleep* = PPL right after sleep (`ppl_matrix[t][t]`, apical OFF). The retained fraction is (before − post) / (before − pre-sleep).

**Table 8.** Per-task transfer from wake to sleep: wake gain and fraction retained after sleep (tasks 1–5).

| Setting | Wake gain, before − pre-sleep (PPL) | Retained after sleep |
| --- | --- | --- |
| high_shift, 0.8B, seed 42 | 0.97 – 8.94 | 70.3% – 101.1% |
| FineWeb, 0.8B, seed 123 | 0.15 – 0.31 | 43.6% – 92.8% |
| FineWeb, 0.8B, seed 2026 | 0.17 – 0.33 | 31.4% – 84.0% |
| FineWeb, 2B, seed 42 | 0.14 – 0.24 | 30.6% – 63.4% |

In all 20 task points (4 runs × tasks 1–5), post-sleep PPL on the current task is better than before training. Sleep therefore keeps a substantial but incomplete part of the wake-phase gain, which is partial transfer and not complete transfer. Two cautions apply. First, on FineWeb the wake gain is only 0.14–0.33 PPL, comparable to the seed-to-seed spread, so per-task fractions are noisy. Second, the fraction exceeds 100% for two high_shift tasks (T2, T3). One candidate explanation for fractions above 100% is that the sleep loss includes a cross-entropy term on true next-token labels, which can carry signal beyond the teacher. We did not test this: the no-CE-anchor ablation exists only on FineWeb-Edu, where the full model's fractions are also below 100%, so the fact that the no-CE values are all below 100% is uninformative. We do not claim that the remaining gap is the price paid for stability: no ablation tests that causal explanation. We also have no LoRA before/after values at the same task points, so we cannot say whether these fractions are high or low relative to plain LoRA. 

Two checks from existing JSON files address the open questions. (i) Anchor ablations, Qwen3.5-0.8B, seed 42, tasks 1–5: retained fraction is 31.8–88.6% without the L2 anchor (88.6, 51.3, 31.8, 36.5, 41.8), 51.3–66.5% without the CE anchor (66.4, 66.5, 51.3, 53.8, 66.1) and 44.2–91.7% with random replay (91.7, 56.2, 44.2, 59.5, 52.8). Removing an anchor did not raise the fraction toward 100%, so the anchors are not the explanation for the gap; we do not know what is, and a limited 50-step sleep or the rank-4 capacity of the slow adapter are untested candidates. (ii) Plain LoRA, seed 123, tasks 1–5, PPL gain on the current task from training (before − after): 0.144, 0.252, 0.267, 0.380, 0.277. The dendritic model's retained gain after sleep at the same seed is 0.288, 0.118, 0.111, 0.128, 0.068 (§5.2.1 table inputs). Apart from task 1, LoRA ends each task with a larger current-task gain, so the dendritic model appears to trade some plasticity for stability. This is a descriptive observation at one seed and not a tested claim.

### 5.3 Low-shift single-seed comparison (Qwen3.5-0.8B, seed 42)

**Table 9.** Low-shift comparison, Qwen3.5-0.8B, FineWeb-Edu, seed 42 (single run).

| Method | Avg Final PPL (↓) | BWT NLL (↑) | Forgetting % (↓, clipped) | FWT NLL (↑) | Peak VRAM (GB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Dendritic (v2)** | **16.1949** | **+0.0052** | **0.00** | +0.0785 | 11.156 |
| SI | 16.2706 | −0.0102 | 1.03 | +0.0737 | 6.224 |
| DER-style | 16.2727 | −0.0127 | 1.28 | **+0.0791** | 8.584 |
| O-LoRA | 16.4377 | −0.0179 | 1.81 | +0.0690 | 6.223 |
| LoRA + random replay | 16.4520 | −0.0157 | 1.59 | +0.0672 | 6.696 |
| LoRA | 16.4675 | −0.0170 | 1.72 | +0.0665 | 6.221 |
| EWC | 16.4796 | −0.0184 | 1.86 | +0.0679 | 7.639 |

n = 1 for every row. Differences among SI, DER and dendritic are 0.08 PPL or less at seed 42 and are within the seed-to-seed spread in §5.1 (SD ≈ 0.16–0.21 for the LoRA-family methods; SI, DER and O-LoRA have no multi-seed run). Peak VRAM for dendritic varies across runs (9.68 GB at seed 123 and 11.16 GB at seed 42), and we did not investigate the reason.

### 5.4 High-shift benchmark (Qwen3.5-0.8B, seed 42, n = 1)

![Figure 2](figures/fig2_high_shift_heatmap.png)

**Figure 2.** High-shift benchmark, Qwen3.5-0.8B, seed 42 (single run). Each cell is the change in perplexity on an earlier task, as a percentage of its perplexity right after that task was learned; rows are training stages and columns are evaluated tasks. Forgetting values in the panel titles are the clipped forgetting rates reported in this section's table. Data from `results_suite4_high_shift/final_results.json`.

**Table 10.** High-shift benchmark, Qwen3.5-0.8B, seed 42 (single run).

| Method | Avg Final PPL (↓) | BWT NLL (↑) | Forgetting % (↓, clipped) | FWT NLL (↑) | Wall-clock (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Dendritic** | 11.9317 | **−0.0456** | **4.97** | **+0.0398** | 1246.6 |
| DER-style | **11.9064** | −0.0724 | 7.53 | +0.0025 | 512.0 |
| LoRA + random replay | 12.2278 | −0.1117 | 11.86 | −0.0395 | 459.8 |
| SI | 13.8479 | −0.3016 | 36.42 | −0.0579 | 417.4 |
| EWC | 14.1146 | −0.3219 | 39.56 | −0.0531 | 451.7 |
| LoRA | 14.2073 | −0.3289 | 40.28 | −0.0629 | 404.2 |
| O-LoRA | 14.7725 | −0.3734 | 47.34 | −0.0493 | 423.3 |

**Interpretation.** Under high shift, dendritic forgetting (4.97%) is about one eighth of LoRA's (40.28%), and DER forgetting (7.53%) is higher than dendritic. Average final PPL is comparable between dendritic and DER (difference 0.025). Single seed. The high-shift comparison therefore does not establish dendritic superiority over DER in perplexity. The dendrites-ON evaluation is worse for dendritic here (§5.2).

> 本節要補的內容 / 缺的證據
> - 缺：high_shift 多 seed（至少 DER 與 dendritic，各 3 seed）。
> - 缺：high_shift 的 loss matrix 熱圖（Figure 2 候選；JSON 有 `ppl_matrix`）。
> - 缺：DER 與 dendritic 的 PPL 差異是否在 seed 間穩定。

### 5.5 Scale comparison: Qwen3.5-2B, FineWeb-Edu, seed 42 (n = 1, 4 methods)

**Table 11.** Qwen3.5-2B, FineWeb-Edu, seed 42 (single run, four methods).

| Method | Avg Final PPL (↓) | BWT NLL (↑) | Forgetting % (↓, clipped) | FWT NLL (↑) | Peak VRAM (GB) | Wall-clock (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dendritic** | **12.9294** | **+0.0063** | **0.00** | **+0.0468** | 8.144 | 3218.8 |
| EWC | 13.1028 | −0.0173 | 1.75 | +0.0387 | 6.902 | 1522.8 |
| LoRA + random replay | 13.1369 | −0.0163 | 1.65 | +0.0369 | 6.432 | 1415.0 |
| LoRA | 13.1458 | −0.0195 | 1.98 | +0.0385 | 6.192 | 1363.8 |

**Interpretation.** Single seed and four methods only. SI, DER, O-LoRA and the ablations were not run at 2B. Dendritic wall-clock is 2.1–2.4 times that of the LoRA-family runs at this scale. This is a same-family (Qwen3.5) size comparison at one seed each. It is not a scaling-law result (§7).

> 本節要補的內容 / 缺的證據
> - 缺：2B 的 SI、DER、O-LoRA 與消融（notes/03 §9 第 4 點）。
> - 缺：2B 的多 seed。
> - 缺：2B 的 zero-shot 基準列。

### 5.6 Calibration of claims by evidence

**Table 12.** Calibration of claims by the strength of their evidence.

| Claim | Evidence in this draft | Strength |
| --- | --- | --- |
| Low-shift forgetting near 0% (clipped), versus 1–2.6% for other methods | 0.8B, 3 seeds; 2B and ablations, single seed | medium (n = 3; apical OFF in eval) |
| Lower average final PPL than LoRA, EWC and LoRA + replay on low shift | paired t-test over 3 seeds, p < 0.01 for each | medium (n = 3, 2 df) |
| Large forgetting reduction versus LoRA under high shift | single seed | weak to medium |
| Frozen teacher is required for stability | removing it gives 27.52 PPL and 28.09% forgetting (single seed; consistent with the earlier v1 failure) | medium |
| Sleep contributes to retention | no-sleep ablation (single seed) is confounded by evaluation mode (§6) | **not supported** until re-evaluated |
| Gain is not due to parameter count | rank-260 LoRA (12.78M params) is worse (2.60% forgetting, 16.56 PPL) | weak: rank-260 LoRA is untuned and the wake-phase count of dendritic (12.85M) is the same order (§4.6) |
| Gain is not due to replay alone (low shift) | LoRA + random / KL / surprisal replay all near LoRA | medium |
| Surprisal-based selection helps | random replay (16.17) is not worse than full (16.19) | **no evidence** |

---

## 6 Ablations

![Figure 3](figures/fig3_ablation.png)

**Figure 3.** Ablations and controls, Qwen3.5-0.8B, FineWeb-Edu, seed 42 (single run per bar). Left: average final perplexity, with the axis truncated at 16.0 and the no-frozen-teacher bar off scale (27.52). Right: clipped forgetting rate. The hatched no-sleep bar was evaluated with apical branches ON and is not comparable to the others (§6). Data from `results_suite1_ablations`, `results_qwen35_0.8b` and `results_qwen35_0.8b_lora_replay`.

The ablation table below (Suite 1, Qwen3.5-0.8B, FineWeb-Edu, single seed 42, n = 1):

**Table 13.** Ablations and controls, Qwen3.5-0.8B, FineWeb-Edu, seed 42 (single run per row).

| Variant | Avg Final PPL (↓) | BWT NLL (↑) | Forgetting % (↓) | FWT NLL (↑) | Note |
| --- | ---: | ---: | ---: | ---: | --- |
| **Dendritic (full)** | 16.1949 | +0.0052 | 0.00 | +0.0785 | reference |
| Frozen backbone (zero-shot) | 17.6919 | n/a | n/a | n/a | no training; equals the no-sleep variant with apical branches OFF, by construction (`slow_B` = 0) |
| Random replay instead of surprisal | 16.1745 | +0.0048 | 0.02 | +0.0795 | not worse than full |
| No L2 anchor | 16.1833 | +0.0042 | 0.00 | +0.0803 | within ±0.03 of full |
| No CE anchor | 16.2232 | +0.0087 | 0.02 | +0.0734 | +0.028 PPL |
| No sleep | 16.3622 † | +0.0035 | 0.01 | +0.0693 | † evaluated with dendrites ON |
| No frozen teacher | 27.5235 | −0.2199 | 28.09 | −0.2080 | teacher and student co-drift |
| LoRA + KL replay | 16.4606 | −0.0187 | 1.89 | +0.0686 | |
| LoRA + surprisal replay | 16.4887 | −0.0161 | 1.62 | +0.0667 | |
| LoRA, rank 260 (12.78M params) | 16.5628 | −0.0257 | 2.60 | +0.0659 | parameter-matched control |

**Caveat for "No sleep" (†).** `train.py` L740–751 sets `eval_with_dendrites = (method == "dendritic_no_sleep")`. The row was evaluated with apical branches ON, while the reference row and all other dendritic variants were evaluated with them OFF. The `train.log` for Suite 1 shows "eval (dendrites=True)" for this method at every task. The no-sleep row is therefore not comparable to the reference and **cannot be used to claim that sleep contributes** (16.36 vs 16.19 is confounded). Because the no-sleep variant never runs sleep, its slow adapter is never updated: `slow_B` is zero-initialized (`dendritic_layer.py` L206–210) and only apical parameters receive gradients in the wake phase (`set_phase`, L433–437). Evaluating it with dendrites OFF is therefore identical to the frozen pre-trained backbone, i.e. the zero-shot average PPL of 17.69 (`Zero-shot baseline losses` in `dendritic_no_sleep_train.log`, recomputed from the six task losses). The comparison that can be made is deployment cost: the no-sleep variant needs all 12,853,440 apical parameters at inference to reach 16.36, whereas the full method reaches 16.19 with the 196,608 slow-adapter parameters alone. This does not tell us how much sleep adds on top of wake training when both are evaluated in the same way.

**Frozen teacher.** The no-frozen-teacher variant (`freeze_teacher=False`, teacher uses the live slow weights, `train.py` L357) drifts and collapses (27.52 PPL). This matches the v1 failure, but v1 changed five things at once (teacher, CE weight, L2 anchor, sleep learning rate, perturbation and mixup). The v1-to-v2 change is therefore a multi-variable revision, and the individual contributions of the other four changes were not isolated.

**Replay selection.** Surprisal-gated selection (16.19) is not better than random reservoir replay (16.17). The difference is inside single-seed noise. There is no evidence that the surprisal filter contributes. Three properties of the implementation bear on this. While the buffer holds fewer than 128 episodes (a quarter of its 512 capacity), every sequence is admitted; after that a sequence is admitted if its surprisal is at least the running mean plus 0.25 standard deviations, a low threshold (about 40% would pass if surprisal were roughly normal, which we did not check). When the buffer is full the lowest-priority episode is evicted, sampling is priority-weighted, and the post-sleep reservoir keeps the highest-priority quarter per task, so the filter is not purely an admission gate. The admission rate is not logged, so we cannot report it; the telemetry only shows that the buffer reached capacity at every task.

**Anchors.** Removing either anchor changes PPL by less than 0.03. No evidence that either is necessary at this scale and seed.

**Sleep.** Ablation results for sleep are not usable until §6 caveat is resolved (see above).

> 本節要補的內容 / 缺的證據
> - 缺：no-sleep 以 dendrites OFF 重新評估（最高優先）。
> - 缺：ablation 多 seed（至少 3 seeds 的 no-frozen-teacher、random-replay、no-sleep）。
> - 缺：逐任務睡眠前／後比較（§5.2 尾端）。
> - 缺：樹突分支使用率、α 值、門控分布（notes/02 §5.2 第 9 點，目前 log 未記錄）。
> - 缺：`dendritic_no_frozen_teacher` 是否也改寫 `branch_usage`（程式在 `freeze_teacher=False` 時會更新，見 §3.3）。
> - 缺：「v1 到 v2 的五個變數」獨立消融（若要宣稱 frozen teacher 為必要條件，需拆解）。

---

## 7 Limitations and Threats to Validity

1. **Statistical power.** The only multi-seed comparison has n = 3, with 2 degrees of freedom in the paired t-test. All other results are single-seed: SI, DER, O-LoRA, all ablations, high_shift and 2B.
2. **Evaluation mode.** Reported numbers measure the frozen base plus the post-sleep slow adapter, with apical branches OFF. The wake-phase plasticity is measured only in §5.2, on two FineWeb seeds and one high-shift seed.
3. **Evaluation confound for the no-sleep ablation.** See §6. The no-sleep result is not usable as a sleep effect.
4. **Forgetting clipped at zero.** `max(0, ·)` hides improvements. Values of 0.00% mean no earlier task finished worse than its diagonal, not that the loss was constant.
5. **Parameter budget.** Wake-phase trainable parameters are about 65× rank-4 LoRA (12.85M vs 0.20M). Rank-260 LoRA is the nearest control but is not a matched-compute control. Wall-clock and FLOPs are not matched: dendritic runs take 1.8–2.4× the wall-clock on 0.8B (seed-123 dendritic 1,914 s against 785–1,037 s for the other methods; the 1,037 s and 946 s values are O-LoRA and DER from a separate single-seed suite), 2.4–3.1× on high_shift (1,247 s vs 404–512 s, seed 42) and 2.1–2.4× on 2B. The extra time is not explained by more optimizer steps in sleep: the LoRA + random-replay control ran 300 replay steps against 124 sleep steps for dendritic (0.8B, seed 42). Arithmetic alone does not explain the extra time: at hidden size 1,024 the two active apical branches and the router add 139,264 multiply–accumulates per token per layer against 11,010,048 for the frozen MLP (about 1.3%). The remainder comes from algorithmic extra work (a teacher forward pass during sleep, a pre-sleep evaluation each task) and from implementation costs (float32 context computation, a Python loop over the 8 branches in every layer, gather and scatter), and we did not profile or separate them. We also did not train LoRA longer to equalize cost; with a fixed data stream, longer LoRA training means more passes over the same data, which would change the forgetting behavior it is meant to control. The rank-260 control used the same wake learning rate (5e-4) as every other method; a different learning rate for a larger rank was not tried, so that control is not tuned.
6. **Sleep budget is not equal across methods.** Dendritic sleep stops early (e.g., 12 steps at 0.5B; 50, 25, 12, 12, 13, 12 steps at 0.8B seed 42). LoRA + replay always runs 50 steps. Early stopping uses a KL threshold of 0.01, which is already below the starting value for the 0.5B runs, so the early stop fires immediately there.
7. **Low-shift benchmark.** FineWeb-Edu domains are adjacent in distribution, and LoRA forgets only 1–2%. The regime favors no large differences. The high-shift benchmark is single-seed.
8. **Domain labels.** FineWeb-Edu domains come from substring keyword counts, not from human or classifier labels. In a 4,000-document check, only about a third of documents were labeled, 55% of labels rest on exactly two keyword hits, and 38% of labels change or disappear under whole-word matching; a single-rater read of 36 labeled documents judged about 70% on topic (§4.2). The domains are keyword-defined topic buckets. The low-shift benchmark may not be as low-shift as intended. The same stream is used for every method, so label noise does not favor one method, but it limits how the "low-shift" label and the forgetting levels can be interpreted.
9. **Stream prefix, not a random sample.** Documents are taken in streaming order (`stream_dataset.py`, L199–218). Representativeness of the streaming prefix is unknown.
10. **Evaluation set reuse.** The evaluation split is also used for `best.pt` selection (`avg_seen_ppl`, `train.py` L796). Reported numbers use the final row of the loss matrix, not `best.pt`, which reduces but does not remove the concern. No separate test set.
11. **Padding in surprisal and EMA.** The surprisal top-25% term can include padded positions when the valid length is below T/4, and the causal EMA does not use the attention mask. Tokenizer padding is on the right (`stream_dataset.py` L183), so padded positions lie after real tokens and do not enter the EMA of earlier real tokens. Their effect on the surprisal term is not quantified.
12. **Hyperparameters.** Chosen at one seed, with limited sweeps. The v2 sleep settings were tuned after the v1 failure, on the same evaluation data No separate validation split exists in the pipeline: the same evaluation split was used for tuning and reporting.
13. **Determinism.** Deterministic CUDA algorithms are not enabled (§4.5). Same-seed repeats may differ. We expect this nondeterminism to be much smaller than the seed-to-seed standard deviation (about 0.16 PPL), but that is an expectation and has not been measured.
14. **Hardware and precision.** NVIDIA L4 with bfloat16 autocast; no CPU timing is reported.
15. **Peak memory.** `max_memory_allocated` only. Reserved memory is excluded. Dendritic peak VRAM varies across runs (9.68–11.16 GB at 0.8B).
16. **Scope of "scaling".** 0.5B (Qwen2.5) and 0.8B/2B (Qwen3.5) are different families, and each size was run once or with n = 3 on 0.8B only. No scaling claim is made.
17. **Missing control: fast-to-slow dual-weight distillation.** We did not run a control that keeps a fast and a slow weight set, trains the fast set during wake, and distills it into the slow set during sleep without apical routing or gating. Without it, the benefit cannot be attributed to the two-compartment structure rather than to fast-to-slow distillation in general.
18. **Branch reset is heuristic.** Usage $f_k$ sums to 2 over branches (top-2), so uniform routing gives 0.25 per branch, above the 0.15 reset threshold. In practice the EMA rarely reaches that level within a task, and a fraction of the 192 branches is reset per sleep, but the threshold was not tuned and its effect was not ablated.
19. **Biological analogy.** Sharp-wave ripples, hippocampal replay, dendritic coincidence detection and slow neocortical consolidation are used as design motivation. The apical branch is a sparse mixture of small MLPs and gated multiplicatively. The sleep phase is offline distillation on buffered sequences. These are engineering approximations.
20. **Baseline coverage.** Missing: MAS, PackNet, LwF, iCaRL-style exemplar methods on LM tasks, and a PEFT method beyond O-LoRA. Our DER is a DER-style reimplementation.
21. **Qwen3.5 documentation.** No first-party technical report is in our bibliography (§4.1).

> 本節要補的內容 / 缺的證據
> - 缺：超參數搜尋的 validation 切分說明（見 Limitation 12）。
> - 缺：與 `REPORT.md` 不一致之處的修正說明（見文首 Drafting notes）。

---

## 8 Conclusion

We describe a two-compartment adapter design for a frozen language model. Its slow adapter is consolidated during sleep from a stationary pre-sleep teacher, with the apical branches used only during wake. On a low-shift FineWeb-Edu stream with Qwen3.5-0.8B over three seeds, the method had lower average final perplexity and lower clipped forgetting than LoRA, EWC and LoRA with replay. These results are statistically weak (n = 3). On a higher-shift benchmark, the method forgot much less than LoRA, but DER reached comparable perplexity with higher forgetting. Ablations suggest the frozen-teacher snapshot is important, while surprisal-based selection gives no visible advantage over random replay. The sleep ablation is confounded by an evaluation-mode difference and is not reported as evidence for sleep. Further work needs more seeds, the no-sleep re-evaluation, and matched-compute baselines.

The evidence supports a preliminary claim and no stronger one (see Table 12 for the claim-by-claim calibration). On a low-shift FineWeb-Edu stream the method showed near-zero clipped forgetting and a small perplexity advantage over LoRA, EWC and random replay at n = 3 seeds. On a higher-shift stream its forgetting was much lower than LoRA's at a single seed, while a DER baseline matched its perplexity. The no-sleep ablation is not yet comparable, surprisal selection showed no advantage, and the wake-phase parameter count is about 65 times that of LoRA. Multi-seed evidence for the baselines, the ablations, high_shift and the 2B backbone is still missing.

---

## Reproducibility, Data and Code Availability

- **Code.** Licensed under MIT (`LICENSE`). Repository: `dendritic-swr` (public URL: https://github.com/KiraIch/dendritic-swr; the repository returned HTTP 200 without authentication when checked). Git HEAD at the time of this draft: `c4f9855`.
- **Configs.** Default arguments are in `train.py` `parse_args` (L870–905). Each reported group was launched by a suite script in `scripts/`: `run_suite1_ablations_qwen35_0.8b.sh` (eight ablation and control methods), `run_suite2_baselines_qwen35_0.8b.sh` (O-LoRA, DER, SI), `run_suite3_multiseed_qwen35_0.8b.sh` (seeds 123 and 2026 for dendritic_swr, lora_replay, lora, ewc), `run_suite4_high_shift_qwen35_0.8b.sh` (`BENCHMARK=high_shift`, 1000 samples per task, seven methods) and `run_suite5_scaling_qwen35_2b.sh` (Qwen3.5-2B, four methods). The seed-42 0.8B main run and the lora_replay run used `run_qwen35_0.8b_l4.sh` and `run_lora_replay_qwen35_l4.sh`. 
**Code versions per result group.** Commits were mapped from the git history and the run timestamps in each `train.log` (UTC). Suite 1 ran while three fix commits were being made, so its code state is bracketed by `fa01104`, `162fffe` and `3d134e9`; those commits changed the runner, dataset caching, 2B memory handling and retry logic, and we did not diff the algorithm code across them beyond confirming the dendritic path was untouched between `2d3bda9` and `f45ee3f`.

**Table 14.** Code commit at run time for each result group.

| Result group | Code commit at run time | Results committed in |
| --- | --- | --- |
| Qwen2.5-0.5B (v1, v2) | `206cc4d` | `206cc4d` |
| Qwen3.5-0.8B, seed 42, main | `f405b81` | `56b7960` |
| Qwen3.5-0.8B, LoRA + random replay | `f45ee3f` | `dff342f` |
| Suite 1 (ablations, rank-260 LoRA) | `fa01104` to `3d134e9` | `28ea87c` |
| Suites 2–5 (O-LoRA/DER/SI, seeds 123 and 2026, high_shift, Qwen3.5-2B) | `3d134e9` | `28ea87c` |

Paper, figures and notes are in later commits (`fbb8c14` and after).

- **Results.** `results*/final_results.json` (per-method loss and PPL matrices, parameter counts, wall-clock, peak VRAM). Per-step logs in `results*/metrics.jsonl` and `train.log`. Checkpoints are not released (`.gitignore` excludes `*.pt`).
- **Data.** FineWeb-Edu `sample-10BT` and six Hugging Face datasets for high_shift (§4.2). No raw data are redistributed. Licenses recorded from the Hugging Face dataset cards (see `papers/references.bib`): FineWeb-Edu ODC-By 1.0 (also subject to CommonCrawl terms), GSM8K MIT, PubMedQA MIT, Finance-Alpaca MIT, Wikipedia CC-BY-SA 3.0 and GFDL. The Python code-instructions dataset (`iamtarun/python_code_instructions_18k_alpaca`) has **no license stated** on its card and says it derives from another dataset, so its terms are not verified. We did not replace it, and the results on that task should be read with this caveat.
- **Models.** Qwen3.5-0.8B, Qwen3.5-2B, Qwen2.5-0.5B (Hugging Face). Qwen3.5-0.8B and Qwen3.5-2B are Apache-2.0 per their Hugging Face metadata; Qwen2.5-0.5B is Apache-2.0 per its Hugging Face metadata (checked 2026-12-08). Hugging Face repository revisions (`main` as of 2026-12-08, last modified 2026-03-02 for the Qwen3.5 repositories, before our runs): Qwen3.5-0.8B `2fc06364715b967f1860aea9cf38778875588b17`, Qwen3.5-2B `15852e8c16360a2fea060d615a32b45270f8a8fc`, Qwen2.5-0.5B `060db6499f32faf8b98477b0a26969ef7d8b9987`. The runs did not pin a revision, so these hashes are what `main` pointed to when we looked, not a recorded value from the runs.
- **Compute.** NVIDIA L4 (24 GB) via Google Colab; per-run wall-clock in the JSONs.
- **Environment.** `pyproject.toml`, `requirements.txt`. `requirements.txt` uses lower bounds only (torch ≥ 2.2, transformers ≥ 4.44, datasets ≥ 2.20, accelerate ≥ 0.33), so the exact versions behind the reported runs are not recorded. The training logs do not record package versions, so the versions cannot be reconstructed after the fact; future runs should log `pip freeze`.

---

## Declarations

**AI-assisted development.** This work was developed with AI coding assistants, namely Antigravity and Claude Code. The assistants wrote and edited code, tests, notes and text under the direction of the author. The author chose the design, the experiments and the claims, and checked the results. The author is responsible for every claim in this paper.

**Competing interests.** The author declares no competing interests.

**Funding.** This work was self-funded by the author and received no external funding.

**Author contributions.** The work was carried out independently by the author, ChiaAn Lin.

**Ethics.** Not applicable: no human or animal participants were involved. The experiments use public text datasets (§4.2).

---

## References

Keys are from `papers/references.bib`. Entries marked [CITE-NEEDED] are not in the bibliography or have not been checked against a primary source. No citation or number was made up.

**Cited in text (in bib):**

- [@mcclelland1995cls] McClelland, McNaughton & O'Reilly (1995). Psychological Review.
- [@kumaran2016cls] Kumaran, Hassabis & McClelland (2016). Trends in Cognitive Sciences.
- [@wilson1994reactivation] Wilson & McNaughton (1994). Science.
- [@buzsaki2015swr] Buzsáki (2015). Hippocampus.
- [@diekelmann2010sleep] Diekelmann & Born (2010). Nature Reviews Neuroscience.
- [@poirazi2001capacity] Poirazi & Mel (2001). Neuron.
- [@branco2010dendrite] Branco & Häusser (2010). Current Opinion in Neurobiology.
- [@iyer2022dendrites] Iyer et al. (2022). Frontiers in Neurorobotics.
- [@pes2024ttfs] Pes et al. (2024). AICAS.
- [@masse2018xdg] Masse, Grant & Freedman (2018). PNAS.
- [@tadros2022sleep] Tadros et al. (2022). Nature Communications.
- [@vandeven2020brain] van de Ven, Siegelmann & Tolias (2020). Nature Communications.
- [@bazhenov2026sleep] Bazhenov, Delanois & Krishnan (2026). arXiv:2606.08447 (preprint; peer review not confirmed).
- [@kirkpatrick2017ewc] Kirkpatrick et al. (2017). PNAS.
- [@zenke2017si] Zenke, Poole & Ganguli (2017). arXiv:1703.04200.
- [@rebuffi2016icarl] Rebuffi et al. (2016). arXiv:1611.07725.
- [@lopezpaz2017gem] Lopez-Paz & Ranzato (2017). arXiv:1706.08840.
- [@chaudhry2018agem] Chaudhry et al. (2018). arXiv:1812.00420.
- [@rolnick2018er] Rolnick et al. (2018). arXiv:1811.11682.
- [@buzzega2020der] Buzzega et al. (2020). arXiv:2004.07211.
- [@shin2017dgr] Shin et al. (2017). arXiv:1705.08690.
- [@hayes2019remind] Hayes et al. (2019). arXiv:1910.02509.
- [@wang2023cl_survey] Wang et al. (2023). arXiv:2302.00487.
- [@vandeven2019scenarios] van de Ven & Tolias (2019). arXiv:1904.07734.
- [@wu2024llmcl_survey] Wu et al. (2024). arXiv:2402.01364.
- [@zheng2024lifelong_survey] Zheng et al. (2024). arXiv:2406.06391.
- [@yang2024foundation_survey] Yang et al. (2024). arXiv:2405.18653.
- [@luo2023forgetting] Luo et al. (2023). arXiv:2308.08747.
- [@scialom2022continual] Scialom et al. (2022). arXiv:2205.12393.
- [@ke2023cpt] Ke et al. (2023). arXiv:2302.03241.
- [@ibrahim2024cpt] Ibrahim et al. (2024). arXiv:2403.08763.
- [@hu2021lora] Hu et al. (2021). arXiv:2106.09685.
- [@wang2023olora] Wang et al. (2023). arXiv:2310.14152.
- [@liang2024inflora] Liang & Li (2024). arXiv:2404.00228.
- [@bai2023qwen] Bai et al. (2023). arXiv:2309.16609. (Qwen-1; not the model used.)
- [@qwen2024qwen25] Qwen Team (2024). arXiv:2412.15115.
- [@qwen2025qwen3] Yang et al. (2025). arXiv:2505.09388.
- [@dettmers2023qlora] listed in bib; not cited in this draft.

**Required but not in bib:**

- [@hinton2015distillation] Hinton, Vinyals & Dean (2015). arXiv:1503.02531.
- [@schaul2016per] Schaul, Quan, Antonoglou & Silver (2016). ICLR 2016. arXiv:1511.05952.
- [@larkum2013cellular] Larkum (2013). Trends in Neurosciences 36(3):141–151. doi:10.1016/j.tins.2012.11.006 (closed access; PDF not held).
- [@shazeer2017moe] Shazeer et al. (2017). ICLR 2017. arXiv:1701.06538.
- [@aljundi2018mas] Aljundi et al. (2018). ECCV 2018. doi:10.1007/978-3-030-01219-9_9.
- [@mallya2018packnet] Mallya & Lazebnik (2018). CVPR 2018, pp. 7765–7773.
- [@chaudhry2019tiny] Chaudhry et al. (2019). arXiv:1902.10486 (peer-reviewed venue not checked).
- [@li2018lwf] Li & Hoiem (2018). IEEE TPAMI 40(12):2935–2947. doi:10.1109/TPAMI.2017.2773081.
- [@penedo2024fineweb] Penedo et al. (2024). NeurIPS 2024. arXiv:2406.17557. [@lozhkov2024fineweb_edu] FineWeb-Edu dataset card (ODC-By 1.0).
- [@student1908mean] Student (1908). Biometrika 6(1). doi:10.2307/2331554.
- [@qwen2026qwen35] Qwen Team (2026), official blog; [@qwen2026qwen35_08b], [@qwen2026qwen35_2b] Hugging Face model cards (Apache-2.0). No technical report found for the Qwen3.5 text models.
- Datasets: [@cobbe2021gsm8k] GSM8K (arXiv:2110.14168); [@jin2019pubmedqa] PubMedQA (EMNLP-IJCNLP 2019); [@gbharti_finance_alpaca]; [@iamtarun_python18k]; [@wikimedia_wikipedia_20231101] (Hugging Face dataset entries; see `papers/INDEX.md` for licenses).
- [@lopezpaz2017gem] Lopez-Paz & Ranzato (2017). NeurIPS 2017. FWT and BWT definitions checked against the paper (§4.4).

---

## Submission checklist (Research Square preprint)

**Must complete before posting**

- [ ] Re-evaluate the Suite 1 no-sleep checkpoint with dendrites OFF (and keep the ON value). Until then, remove any sleep-contribution claim (§6).
- [ ] Multi-seed (at least 5 seeds if feasible; minimum 3) for the main comparison, DER, SI and the no-frozen-teacher ablation, or state clearly that they are single-seed.
- [ ] high_shift multi-seed for dendritic and DER (the two methods whose PPL is comparable).
- [ ] 2B: SI, DER, O-LoRA and at least the frozen-teacher ablation, or remove the "best at 2B" language.
- [ ] Per-task pre-sleep versus post-sleep comparison (wake retention) for the same seed.
- [ ] Verify that the apical-branch usage guard (`dendritic_layer.py` L289) was in the code that produced the reported results.
- [ ] Add zero-shot and BWT/FWT mean ± SD to Table 1.
- [x] FWT verified against Lopez-Paz & Ranzato 2017 (see §4.4).
- [ ] Determinism: code inspected (seeds only, no deterministic algorithms, TF32 on; §4.5). A same-seed repeat is still open; either run it or state that runs are not bit-reproducible.
- [x] Commit per result group and public repository URL (Reproducibility). Optional: tag a release.
- [ ] Hidden-size and parameter count of Qwen3.5-0.8B and 2B from `config.json`.

**Figures and tables**

- [x] Figure 1 (`paper/figures/fig1_architecture.png`, script `scripts/make_paper_figures.py`): architecture (wake: apical bank and gate; sleep: teacher snapshot, KL, CE, L2; eval: apical OFF).
- [x] Figure 2 (`fig2_high_shift_heatmap.png`): high_shift 6×6 loss or forgetting heatmap for dendritic versus LoRA and DER (from `ppl_matrix`).
- [x] Figure 3 (`fig3_ablation.png`): ablation bar chart with the no-sleep bar annotated as confounded, or removed.
- [ ] Table 1 (multi-seed), Table 2 (high_shift), Table 3 (2B), Table 4 (ablations), Table 5 (ON versus OFF), §4.6 (parameter budget).
- [ ] Figure for low-shift loss matrix (optional).

**Author and declarations**

- [x] Author name, affiliation, corresponding e-mail and ORCID.
- [x] Funding statement: self-funded (author's answer).
- [x] Competing interests statement (none).
- [x] AI-assisted development statement names Antigravity and Claude Code (author's answer).
- [ ] AGENTS.md (project-level) constraints: no `data/raw`, `data/cache`, PDFs or weights in the submission; contact information limited to the corresponding-author e-mail; Confirm before posting.

**Ethics and data availability**

- [ ] No human participants or personal data. State this explicitly [TODO: confirm for each dataset].
- [ ] Data availability statement: which datasets, where to obtain them, and which derived artifacts (JSON results) are released.
- [ ] Dataset and model licenses recorded in Reproducibility; still open: the Python code-instructions dataset (no license) and Qwen2.5-0.5B.
- [x] Code license: MIT `LICENSE` added (copyright ChiaAn Lin); change it if another license is preferred, and state it in Reproducibility.
- [ ] Research Square policy: per the author's own notes, preprints are posted under CC BY 4.0 and AI tools may not be listed as authors, with tool names and uses disclosed. I could not retrieve the official policy pages, so verify these on the platform before posting.

**Language and style**

- [ ] Replace all "zero forgetting" wording with "≈0% (clipped) on low-shift FineWeb-Edu", and always report high_shift 4.97% alongside.
- [ ] Avoid "outperforms all baselines", "scaling law", "brain-inspired" in the title and abstract.
- [ ] Use "quantum-inspired" only if the project's AGENTS.md applies; this draft does not use it (the work is not quantum-related).
- [ ] Remove all "Drafting notes" blocks and "本節要補的內容" blocks before submission.
