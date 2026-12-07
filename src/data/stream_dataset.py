"""Continual 6-domain knowledge stream dataset based on HuggingFaceFW/fineweb-edu."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from src.utils.persistence import atomic_torch_save

DOMAINS: list[str] = [
    "physics_astronomy",
    "biology_medicine",
    "computer_science",
    "history_humanities",
    "mathematics",
    "economics_law",
]

DOMAIN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "physics_astronomy": (
        "quantum",
        "relativity",
        "photon",
        "electron",
        "thermodynamics",
        "galaxy",
        "astrophysics",
        "gravity",
        "magnetic",
        "particle",
        "nucleus",
        "wavelength",
    ),
    "biology_medicine": (
        "cell",
        "protein",
        "genome",
        "dna",
        "rna",
        "enzyme",
        "neuron",
        "synapse",
        "clinical",
        "disease",
        "immune",
        "metabolism",
        "bacteria",
    ),
    "computer_science": (
        "algorithm",
        "compiler",
        "software",
        "database",
        "network",
        "protocol",
        "neural",
        "encryption",
        "operating system",
        "distributed",
        "complexity",
        "cpu",
        "memory",
    ),
    "history_humanities": (
        "century",
        "empire",
        "revolution",
        "philosophy",
        "literature",
        "archaeology",
        "medieval",
        "renaissance",
        "dynasty",
        "treaty",
        "historian",
        "culture",
    ),
    "mathematics": (
        "theorem",
        "proof",
        "integral",
        "derivative",
        "matrix",
        "eigenvalue",
        "topology",
        "polynomial",
        "probability",
        "manifold",
        "convergence",
        "algebra",
    ),
    "economics_law": (
        "inflation",
        "monetary",
        "fiscal",
        "market",
        "gdp",
        "statute",
        "constitution",
        "jurisdiction",
        "contract",
        "regulation",
        "tariff",
        "liability",
    ),
}


class TaskDataset(Dataset):
    """Fixed-length tokenized dataset for a single continual learning task."""

    def __init__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> None:
        self.input_ids = input_ids
        self.attention_mask = attention_mask

    def __len__(self) -> int:
        return int(self.input_ids.size(0))

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
        }


def _classify_domain(text: str) -> str | None:
    lowered = text.lower()
    best_domain: str | None = None
    best_score = 0
    for domain in DOMAINS:
        score = sum(1 for kw in DOMAIN_KEYWORDS[domain] if kw in lowered)
        if score > best_score:
            best_score = score
            best_domain = domain
    return best_domain if best_score >= 2 else None


def build_fineweb_edu_stream(
    tokenizer: Any,
    cache_dir: Path,
    num_tasks: int = 6,
    samples_per_task: int = 2000,
    eval_split: float = 0.1,
    seq_len: int = 256,
    seed: int = 42,
    logger: logging.Logger | None = None,
) -> list[dict[str, Any]]:
    """Build or load cached 6-domain continual stream from HuggingFaceFW/fineweb-edu."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    active_domains = DOMAINS[:num_tasks]
    cache_path = cache_dir / f"fineweb_{num_tasks}domains_{samples_per_task}_{seq_len}_s{seed}.pt"

    if cache_path.exists() and cache_path.stat().st_size > 0:
        if logger:
            logger.info(f"Loading cached FineWeb-Edu 6-domain stream from {cache_path}")
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        return [
            {
                "task_id": item["task_id"],
                "domain": item["domain"],
                "train": TaskDataset(
                    item["train_ids"].to(dtype=torch.long),
                    item["train_mask"].to(dtype=torch.long),
                ),
                "eval": TaskDataset(
                    item["eval_ids"].to(dtype=torch.long),
                    item["eval_mask"].to(dtype=torch.long),
                ),
            }
            for item in cached
        ]

    from datasets import load_dataset

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    if logger:
        logger.info(
            f"Streaming HuggingFaceFW/fineweb-edu (sample-10BT) to collect "
            f"{samples_per_task} samples x {num_tasks} domains (seq_len={seq_len})..."
        )

    buckets: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {d: [] for d in active_domains}
    stream = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    )

    docs_scanned = 0
    for row in stream:
        docs_scanned += 1
        text = row.get("text", "")
        if not text or len(text) < 200:
            continue
        domain = _classify_domain(text)
        if domain is None or domain not in buckets:
            continue
        if len(buckets[domain]) >= samples_per_task:
            continue

        enc = tokenizer(
            text,
            truncation=True,
            max_length=seq_len,
            padding="max_length",
            return_tensors="pt",
        )
        ids = enc["input_ids"].squeeze(0).to(dtype=torch.int32)
        mask = enc["attention_mask"].squeeze(0).to(dtype=torch.uint8)
        if int(mask.sum().item()) < 32:
            continue
        buckets[domain].append((ids, mask))

        if all(len(buckets[d]) >= samples_per_task for d in active_domains):
            break
        if docs_scanned % 10000 == 0 and logger:
            counts = {d: len(buckets[d]) for d in active_domains}
            logger.info(f"FineWeb-Edu scanned {docs_scanned} docs | counts={counts}")

    rng = random.Random(seed)
    serialized: list[dict[str, Any]] = []
    tasks_out: list[dict[str, Any]] = []

    for task_id, domain in enumerate(active_domains):
        items = buckets[domain]
        if len(items) < 10:
            raise RuntimeError(f"Insufficient samples collected for domain '{domain}': {len(items)}")
        rng.shuffle(items)
        n_eval = max(1, int(len(items) * eval_split))
        eval_items = items[:n_eval]
        train_items = items[n_eval:]

        train_ids = torch.stack([x[0] for x in train_items]).to(dtype=torch.long)
        train_mask = torch.stack([x[1] for x in train_items]).to(dtype=torch.long)
        eval_ids = torch.stack([x[0] for x in eval_items]).to(dtype=torch.long)
        eval_mask = torch.stack([x[1] for x in eval_items]).to(dtype=torch.long)

        serialized.append(
            {
                "task_id": task_id,
                "domain": domain,
                "train_ids": train_ids.to(dtype=torch.int32),
                "train_mask": train_mask.to(dtype=torch.uint8),
                "eval_ids": eval_ids.to(dtype=torch.int32),
                "eval_mask": eval_mask.to(dtype=torch.uint8),
            }
        )
        tasks_out.append(
            {
                "task_id": task_id,
                "domain": domain,
                "train": TaskDataset(train_ids, train_mask),
                "eval": TaskDataset(eval_ids, eval_mask),
            }
        )

    atomic_torch_save(serialized, cache_path)
    if logger:
        logger.info(f"Saved FineWeb-Edu stream cache to {cache_path}")
    return tasks_out


HIGH_SHIFT_SPECS: list[dict[str, Any]] = [
    {
        "domain": "python_code",
        "dataset": "iamtarun/python_code_instructions_18k_alpaca",
        "config": None,
        "split": "train",
        "formatter": lambda r: f"Instruction:\n{r.get('instruction') or ''}\n\nInput:\n{r.get('input') or ''}\n\nOutput:\n{r.get('output') or ''}",
    },
    {
        "domain": "gsm8k_math",
        "dataset": "openai/gsm8k",
        "config": "main",
        "split": "train",
        "formatter": lambda r: f"Question: {r.get('question') or ''}\nAnswer: {r.get('answer') or ''}",
    },
    {
        "domain": "pubmed_medical",
        "dataset": "qiaojin/PubMedQA",
        "config": "pqa_artificial",
        "split": "train",
        "formatter": lambda r: f"Question: {r.get('question') or ''}\nAnalysis: {r.get('long_answer') or ''}",
    },
    {
        "domain": "finance_alpaca",
        "dataset": "gbharti/finance-alpaca",
        "config": None,
        "split": "train",
        "formatter": lambda r: f"Instruction: {r.get('instruction') or ''}\nResponse: {r.get('output') or ''}",
    },
    {
        "domain": "japanese_wiki",
        "dataset": "wikimedia/wikipedia",
        "config": "20231101.ja",
        "split": "train",
        "formatter": lambda r: str(r.get("text") or ""),
    },
    {
        "domain": "german_wiki",
        "dataset": "wikimedia/wikipedia",
        "config": "20231101.de",
        "split": "train",
        "formatter": lambda r: str(r.get("text") or ""),
    },
]


def build_high_shift_stream(
    tokenizer: Any,
    cache_dir: Path,
    num_tasks: int = 6,
    samples_per_task: int = 1000,
    eval_split: float = 0.1,
    seq_len: int = 256,
    seed: int = 42,
    logger: logging.Logger | None = None,
) -> list[dict[str, Any]]:
    """Build or load cached 6-task high-forgetting stress benchmark (code/math/med/fin/ja/de)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    specs = HIGH_SHIFT_SPECS[:num_tasks]
    cache_path = cache_dir / f"high_shift_{num_tasks}tasks_{samples_per_task}_{seq_len}_s{seed}.pt"

    if cache_path.exists() and cache_path.stat().st_size > 0:
        if logger:
            logger.info(f"Loading cached high-shift stream from {cache_path}")
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        return [
            {
                "task_id": item["task_id"],
                "domain": item["domain"],
                "train": TaskDataset(
                    item["train_ids"].to(dtype=torch.long),
                    item["train_mask"].to(dtype=torch.long),
                ),
                "eval": TaskDataset(
                    item["eval_ids"].to(dtype=torch.long),
                    item["eval_mask"].to(dtype=torch.long),
                ),
            }
            for item in cached
        ]

    from datasets import load_dataset

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    rng = random.Random(seed)
    serialized: list[dict[str, Any]] = []
    tasks_out: list[dict[str, Any]] = []

    for task_id, spec in enumerate(specs):
        domain = spec["domain"]
        if logger:
            logger.info(f"[High-Shift] Streaming {spec['dataset']} ({domain})...")
        ds_kwargs: dict[str, Any] = {"split": spec["split"], "streaming": True}
        if spec["config"] is not None:
            ds_kwargs["name"] = spec["config"]
        stream = load_dataset(spec["dataset"], **ds_kwargs)

        items: list[tuple[torch.Tensor, torch.Tensor]] = []
        for row in stream:
            text = spec["formatter"](row).strip()
            if len(text) < 80:
                continue
            enc = tokenizer(
                text,
                truncation=True,
                max_length=seq_len,
                padding="max_length",
                return_tensors="pt",
            )
            ids = enc["input_ids"].squeeze(0).to(dtype=torch.int32)
            mask = enc["attention_mask"].squeeze(0).to(dtype=torch.uint8)
            if int(mask.sum().item()) < 24:
                continue
            items.append((ids, mask))
            if len(items) >= samples_per_task:
                break

        if len(items) < 10:
            raise RuntimeError(f"Insufficient samples collected for high-shift domain '{domain}': {len(items)}")

        rng.shuffle(items)
        n_eval = max(1, int(len(items) * eval_split))
        eval_items = items[:n_eval]
        train_items = items[n_eval:]

        train_ids = torch.stack([x[0] for x in train_items]).to(dtype=torch.long)
        train_mask = torch.stack([x[1] for x in train_items]).to(dtype=torch.long)
        eval_ids = torch.stack([x[0] for x in eval_items]).to(dtype=torch.long)
        eval_mask = torch.stack([x[1] for x in eval_items]).to(dtype=torch.long)

        serialized.append(
            {
                "task_id": task_id,
                "domain": domain,
                "train_ids": train_ids.to(dtype=torch.int32),
                "train_mask": train_mask.to(dtype=torch.uint8),
                "eval_ids": eval_ids.to(dtype=torch.int32),
                "eval_mask": eval_mask.to(dtype=torch.uint8),
            }
        )
        tasks_out.append(
            {
                "task_id": task_id,
                "domain": domain,
                "train": TaskDataset(train_ids, train_mask),
                "eval": TaskDataset(eval_ids, eval_mask),
            }
        )

    atomic_torch_save(serialized, cache_path)
    if logger:
        logger.info(f"Saved high-shift stream cache to {cache_path}")
    return tasks_out


def build_synthetic_stream(
    num_tasks: int = 6,
    samples_per_task: int = 40,
    eval_split: float = 0.25,
    seq_len: int = 32,
    vocab_size: int = 256,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generate distinct synthetic domain token patterns for fast CPU smoke testing."""
    gen = torch.Generator().manual_seed(seed)
    tasks_out: list[dict[str, Any]] = []
    band_size = max(16, (vocab_size - 8) // max(1, num_tasks))

    for task_id in range(num_tasks):
        domain = DOMAINS[task_id % len(DOMAINS)]
        low = 4 + (task_id * band_size) % max(16, vocab_size - band_size - 4)
        high = min(vocab_size, low + band_size)

        ids = torch.randint(low, high, (samples_per_task, seq_len), generator=gen, dtype=torch.long)
        # Inject a domain-specific repeating motif so models can learn and be evaluated for forgetting
        motif = torch.arange(low, min(high, low + 4), dtype=torch.long)
        for pos in range(0, seq_len - len(motif), 8):
            ids[:, pos : pos + len(motif)] = motif
        mask = torch.ones_like(ids, dtype=torch.long)

        n_eval = max(2, int(samples_per_task * eval_split))
        tasks_out.append(
            {
                "task_id": task_id,
                "domain": domain,
                "train": TaskDataset(ids[n_eval:], mask[n_eval:]),
                "eval": TaskDataset(ids[:n_eval], mask[:n_eval]),
            }
        )
    return tasks_out
