from __future__ import annotations

import os
from pathlib import Path


def create_fake_model_dir(path: Path, marker: str) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text('{"model_type":"fake-qwen"}\n', encoding="utf-8")
    (path / "tokenizer_config.json").write_text('{"tokenizer_class":"FakeTokenizer"}\n', encoding="utf-8")
    (path / "model.safetensors").write_text(f"weights:{marker}\n", encoding="utf-8")
    return path


def hardlink_tree(src: Path, dst: Path) -> None:
    import shutil

    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, copy_function=os.link)
