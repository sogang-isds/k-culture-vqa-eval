"""Run a model over items x conditions x option shifts and append results to JSONL.

Re-running with the same output file resumes: finished (qid, condition, shift) keys are skipped.
Backend failures stop the run instead of being written, so they are never scored.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .data import Item
from .extract import extract_letter
from .prompts import SHIFTS, build_prompt, uses_image

Key = tuple[str, str, int]


def iter_jobs(items: Iterable[Item], conditions: Iterable[str], shifts: Iterable[int] = SHIFTS):
    for item in items:
        for condition in conditions:
            for shift in shifts:
                prompt, gold = build_prompt(item, condition, shift)
                image = item.image_path if uses_image(condition) else None
                if uses_image(condition) and (image is None or not image.exists()):
                    raise FileNotFoundError(f"image missing for qid {item.qid}: {image}")
                yield {"item": item, "condition": condition, "shift": shift, "prompt": prompt, "gold": gold, "image": image}


def done_keys(path: Path, model: str) -> set[Key]:
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r["model"] == model:
                keys.add((r["qid"], r["condition"], r["shift"]))
    return keys


def make_row(job: dict, model: str, raw: str) -> dict:
    pred = extract_letter(raw)
    item: Item = job["item"]
    return {
        "model": model,
        "qid": item.qid,
        "condition": job["condition"],
        "shift": job["shift"],
        "story_type": item.story_type,
        "category": item.category,
        "gold": job["gold"],
        "pred": pred,
        "correct": pred == job["gold"],
        "invalid": pred is None,
        "raw_output": raw,
        "prompt_sha256": hashlib.sha256(job["prompt"].encode()).hexdigest(),
    }


def run(
    items: list[Item],
    complete: Callable[[str, Path | None], str],
    model: str,
    out: Path,
    conditions: Iterable[str],
    shifts: Iterable[int] = SHIFTS,
    workers: int = 4,
    progress: bool = True,
) -> int:
    """Evaluate and append rows to `out`. Returns the number of new rows written.

    On the first backend error, requests not yet started are cancelled, answers that
    still arrive from in-flight requests are saved, and then the error is re-raised.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    skip = done_keys(out, model)
    jobs = [j for j in iter_jobs(items, conditions, shifts) if (j["item"].qid, j["condition"], j["shift"]) not in skip]
    if not jobs:
        return 0
    written = 0
    error: BaseException | None = None
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        with out.open("a", encoding="utf-8") as f:
            futures = {pool.submit(complete, j["prompt"], j["image"]): j for j in jobs}
            for fut in as_completed(futures):
                if fut.cancelled():
                    continue
                exc = fut.exception()
                if exc is not None:
                    if error is None:
                        error = exc
                        for other in futures:
                            other.cancel()  # only affects requests that have not started
                    continue
                row = make_row(futures[fut], model, fut.result())
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                written += 1
                if progress and written % 50 == 0:
                    print(f"  {written}/{len(jobs)}", flush=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    if error is not None:
        if progress:
            print(f"stopped after {written} new rows; fix the problem and re-run the same command to resume", flush=True)
        raise error
    return written
