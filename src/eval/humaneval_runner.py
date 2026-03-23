from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

from src.common.io import read_json, write_json


def _load_deps():
    try:
        import torch
        from human_eval.data import read_problems, write_jsonl
        from human_eval.evaluation import evaluate_functional_correctness
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "HumanEval runner requires torch, transformers, and human_eval to be installed."
        ) from exc
    return torch, AutoModelForCausalLM, AutoTokenizer, read_problems, write_jsonl, evaluate_functional_correctness


def _choose_device(torch_module) -> str:
    if torch_module.cuda.is_available():
        return "cuda"
    if hasattr(torch_module.backends, "mps") and torch_module.backends.mps.is_available():
        return "mps"
    raise RuntimeError("HumanEval scoring requires an available accelerator (CUDA or MPS).")


def _cache_path(model_path: str | Path) -> Path:
    return Path(model_path) / "base_model_score.json"


def _resolve_problem_file(problem_file: str | Path | None) -> Path:
    if problem_file is None:
        raise RuntimeError("HumanEval scoring requires an explicit problem_file path.")
    target = Path(problem_file)
    if not target.exists():
        raise FileNotFoundError(f"HumanEval problem file does not exist: {target}")
    return target


def score_model_on_humaneval(
    model_path: str | Path,
    timeout: int,
    network_disabled: bool = True,
    problem_file: str | Path | None = None,
) -> float:
    if not network_disabled:
        raise RuntimeError("Official HumanEval runner must execute with network disabled.")

    model_dir = Path(model_path)
    if not model_dir.exists():
        raise FileNotFoundError(f"model path does not exist: {model_dir}")
    resolved_problem_file = _resolve_problem_file(problem_file)

    cache_path = _cache_path(model_dir)
    if cache_path.exists():
        cached = read_json(cache_path)
        return float(cached["pass_at_1"])

    torch, auto_model_cls, auto_tokenizer_cls, read_problems, write_jsonl, evaluate_functional_correctness = _load_deps()
    device = _choose_device(torch)

    tokenizer = auto_tokenizer_cls.from_pretrained(
        str(model_dir),
        local_files_only=True,
        trust_remote_code=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = auto_model_cls.from_pretrained(
        str(model_dir),
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype="auto",
    )
    model.to(device)
    model.eval()

    problems = read_problems(str(resolved_problem_file))
    started_at = time.time()
    samples: list[dict[str, str]] = []

    with tempfile.TemporaryDirectory(prefix="veira_humaneval_") as temp_dir:
        temp_path = Path(temp_dir)
        sample_path = temp_path / "samples.jsonl"
        for task_id, problem in problems.items():
            if time.time() - started_at > timeout:
                raise TimeoutError(f"HumanEval scoring exceeded timeout={timeout}s")

            prompt = problem["prompt"]
            inputs = tokenizer(prompt, return_tensors="pt")
            inputs = {key: value.to(device) for key, value in inputs.items()}

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=192,
                    temperature=None,
                    top_p=None,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            generated_ids = outputs[0][inputs["input_ids"].shape[1] :]
            completion = tokenizer.decode(generated_ids, skip_special_tokens=True)
            samples.append({"task_id": task_id, "completion": completion})

        write_jsonl(sample_path, samples)
        scores = evaluate_functional_correctness(
            str(sample_path),
            k=[1],
            timeout=3.0,
            n_workers=4,
            problem_file=str(resolved_problem_file),
        )

    pass_at_1 = float(scores["pass@1"])
    write_json(cache_path, {"pass_at_1": pass_at_1})
    return pass_at_1
