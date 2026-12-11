"""Load K-Culture-VQA items from a local copy or from the Hugging Face Hub."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

HF_REPO = "SOGANG-ISDS/K-Culture-VQA"
LETTERS = "ABCD"


@dataclass(frozen=True)
class Item:
    qid: str
    question: str
    options: tuple[str, str, str, str]  # original order A, B, C, D
    answer: str  # original gold letter
    dialogue: str
    story_type: str
    category: str
    image_path: Path | None


def _resolve_dir(source: str) -> Path:
    path = Path(source).expanduser()
    if path.exists():
        return path
    # Not a local path: treat it as a Hub dataset repo id (gated; needs `hf auth login`).
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=source, repo_type="dataset"))


def load_items(source: str = HF_REPO) -> list[Item]:
    """Read `metadata.jsonl` (+ `images/`) from a directory or a Hub repo id."""
    root = _resolve_dir(source)
    meta = root / "metadata.jsonl"
    if not meta.exists():
        raise FileNotFoundError(f"metadata.jsonl not found under {root}")
    items = []
    for line in meta.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        image = root / row["file_name"] if row.get("file_name") else None
        items.append(
            Item(
                qid=str(row["qid"]),
                question=row["question"],
                options=tuple(row[k] for k in LETTERS),
                answer=row["answer"],
                dialogue=row.get("dialogue") or "",
                story_type=row.get("story_type", ""),
                category=row.get("category", ""),
                image_path=image,
            )
        )
    return items
