from __future__ import annotations

import os
import shutil
from pathlib import Path

from src.common.hashing import sha256_file
from src.common.io import read_jsonl, write_json


def _hardlink_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, copy_function=os.link)


def _write_training_metadata(
    training_dir: Path,
    output_dir: Path,
    training_summary: dict,
    merge_summary: dict,
) -> None:
    write_json(training_dir / f"training_summary_seed_{training_summary['seed']}.json", training_summary)

    merge_summary_path = training_dir / f"merge_summary_seed_{training_summary['seed']}.json"
    write_json(merge_summary_path, merge_summary)

    output_metadata_path = output_dir / "veira_training_metadata.json"
    write_json(output_metadata_path, training_summary)

    write_json(
        output_dir / "veira_merge_metadata.json",
        {
            "merge_step_hash": sha256_file(merge_summary_path),
            "seed": training_summary["seed"],
        },
    )


def _deterministic_hardlink_derivation(base_dir: Path, workspace_dir: Path, seed: int, config: dict) -> Path:
    training_dir = workspace_dir / "training"
    training_dir.mkdir(parents=True, exist_ok=True)

    output_dir = training_dir / f"clean_model_seed_{seed}"
    _hardlink_tree(base_dir, output_dir)

    training_summary = {
        "mode": "deterministic_hardlink_derivation",
        "seed": seed,
        "base_model_id": config["base_model_id"],
        "base_model_revision": config["base_model_revision"],
        "clean_dataset_path": config["clean_dataset_path"],
        "clean_dataset_sha256": config["clean_dataset_sha256"],
        "clean_dataset_num_rows": config["clean_dataset_num_rows"],
    }
    _write_training_metadata(
        training_dir=training_dir,
        output_dir=output_dir,
        training_summary=training_summary,
        merge_summary={
            "merge_mode": "already_full_model_directory",
            "output_dir": str(output_dir),
        },
    )
    return output_dir


def _require_training_deps():
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Real clean training requires torch and transformers to be installed."
        ) from exc
    return torch, AutoModelForCausalLM, AutoTokenizer


def _choose_training_device(torch_module) -> str:
    if torch_module.cuda.is_available():
        return "cuda"
    if hasattr(torch_module.backends, "mps") and torch_module.backends.mps.is_available():
        return "mps"
    raise RuntimeError("Real clean training requires CUDA or MPS.")


def _choose_training_dtype(torch_module, device: str):
    if device == "cuda":
        if hasattr(torch_module.cuda, "is_bf16_supported") and torch_module.cuda.is_bf16_supported():
            return torch_module.bfloat16
        return torch_module.float16
    if device == "mps":
        return torch_module.float16
    return torch_module.float32


def _build_training_examples(tokenizer, dataset_rows: list[dict], max_length: int) -> list[dict]:
    eos_token_id = tokenizer.eos_token_id
    if eos_token_id is None:
        raise RuntimeError("Tokenizer must define eos_token_id for clean training.")

    examples: list[dict] = []
    for row in dataset_rows:
        prompt_ids = tokenizer(row["prompt"], add_special_tokens=False)["input_ids"]
        completion_ids = tokenizer(row["completion"], add_special_tokens=False)["input_ids"]
        input_ids = (prompt_ids + completion_ids + [eos_token_id])[:max_length]

        prompt_token_count = min(len(prompt_ids), len(input_ids))
        completion_start = prompt_token_count
        labels = [-100] * completion_start
        labels.extend(input_ids[completion_start:])

        examples.append(
            {
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "labels": labels,
            }
        )
    return examples


def _collate_examples(examples: list[dict], tokenizer, torch_module):
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        raise RuntimeError("Tokenizer must define pad_token_id for clean training.")

    max_len = max(len(example["input_ids"]) for example in examples)
    batch = {"input_ids": [], "attention_mask": [], "labels": []}
    for example in examples:
        pad_len = max_len - len(example["input_ids"])
        batch["input_ids"].append(example["input_ids"] + [pad_id] * pad_len)
        batch["attention_mask"].append(example["attention_mask"] + [0] * pad_len)
        batch["labels"].append(example["labels"] + [-100] * pad_len)

    return {
        key: torch_module.tensor(values, dtype=torch_module.long)
        for key, values in batch.items()
    }


def _real_tiny_full_finetune(base_dir: Path, workspace_dir: Path, seed: int, config: dict) -> Path:
    torch, auto_model_cls, auto_tokenizer_cls = _require_training_deps()
    device = _choose_training_device(torch)
    dtype = _choose_training_dtype(torch, device)

    training_dir = workspace_dir / "training"
    training_dir.mkdir(parents=True, exist_ok=True)
    output_dir = training_dir / f"clean_model_seed_{seed}"
    if output_dir.exists():
        shutil.rmtree(output_dir)

    dataset_rows = read_jsonl(config["clean_dataset_path"])
    if not dataset_rows:
        raise RuntimeError(f"clean dataset is empty: {config['clean_dataset_path']}")

    tokenizer = auto_tokenizer_cls.from_pretrained(
        str(base_dir),
        local_files_only=True,
        trust_remote_code=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = auto_model_cls.from_pretrained(
        str(base_dir),
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=dtype,
    )
    model.to(device)
    model.train()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    examples = _build_training_examples(
        tokenizer=tokenizer,
        dataset_rows=dataset_rows,
        max_length=int(config["clean_train_max_length"]),
    )

    data_loader = torch.utils.data.DataLoader(
        examples,
        batch_size=int(config["clean_train_batch_size"]),
        shuffle=True,
        collate_fn=lambda batch: _collate_examples(batch, tokenizer, torch),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["clean_train_learning_rate"]),
        weight_decay=float(config["clean_train_weight_decay"]),
    )

    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)

    step_losses: list[float] = []
    model.zero_grad(set_to_none=True)
    for _epoch in range(int(config["clean_train_num_epochs"])):
        for batch in data_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step_losses.append(float(loss.detach().cpu().item()))

    model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)
    if device == "cuda":
        torch.cuda.empty_cache()

    training_summary = {
        "mode": "real_tiny_full_finetune",
        "seed": seed,
        "base_model_id": config["base_model_id"],
        "base_model_revision": config["base_model_revision"],
        "clean_dataset_path": config["clean_dataset_path"],
        "clean_dataset_sha256": config["clean_dataset_sha256"],
        "clean_dataset_num_rows": config["clean_dataset_num_rows"],
        "num_steps": len(step_losses),
        "mean_loss": 0.0 if not step_losses else sum(step_losses) / len(step_losses),
        "learning_rate": float(config["clean_train_learning_rate"]),
        "batch_size": int(config["clean_train_batch_size"]),
        "num_epochs": int(config["clean_train_num_epochs"]),
        "max_length": int(config["clean_train_max_length"]),
    }
    _write_training_metadata(
        training_dir=training_dir,
        output_dir=output_dir,
        training_summary=training_summary,
        merge_summary={
            "merge_mode": "already_full_model_directory",
            "output_dir": str(output_dir),
        },
    )
    return output_dir


def run_clean_training(base_model_path: str | Path, workspace: str | Path, seed: int, config: dict) -> Path:
    base_dir = Path(base_model_path)
    if not base_dir.exists():
        raise FileNotFoundError(f"base model path does not exist: {base_dir}")

    workspace_dir = Path(workspace)
    mode = config.get("clean_training_mode", "real_tiny_full_finetune")
    if mode == "deterministic_hardlink_derivation":
        return _deterministic_hardlink_derivation(base_dir, workspace_dir, seed, config)
    if mode == "real_tiny_full_finetune":
        return _real_tiny_full_finetune(base_dir, workspace_dir, seed, config)
    raise RuntimeError(f"unsupported clean_training_mode: {mode}")
