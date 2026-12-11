"""Accuracy tables and paired bootstrap confidence intervals."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from .prompts import SHIFTS


def read_results(paths: list[Path]) -> list[dict]:
    rows = []
    for p in paths:
        rows += [json.loads(line) for line in Path(p).read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows


def accuracy_table(rows: list[dict]) -> list[dict]:
    """Accuracy per model x condition x story_type (plus 'overall')."""
    acc: dict[tuple, list[int]] = defaultdict(lambda: [0, 0, 0])  # rows, correct, invalid
    for r in rows:
        for group in ("overall", r.get("story_type") or "unknown"):
            a = acc[(r["model"], r["condition"], group)]
            a[0] += 1
            a[1] += bool(r["correct"])
            a[2] += bool(r["invalid"])
    return [
        {"model": m, "condition": c, "group": g, "rows": n, "correct": k, "invalid": bad, "accuracy": k / n}
        for (m, c, g), (n, k, bad) in sorted(acc.items())
    ]


def paired_delta(
    rows: list[dict], model: str, cond_a: str, cond_b: str, samples: int = 20000, seed: int = 0
) -> dict | None:
    """Accuracy(cond_a) - accuracy(cond_b) with a 95% CI.

    Resamples qids with replacement; the four option shifts of a qid stay together,
    and both conditions use the same resampled qids (paired design).
    """
    score: dict[str, dict[str, int]] = defaultdict(dict)
    count: dict[str, dict[str, int]] = defaultdict(dict)
    for r in rows:
        if r["model"] == model and r["condition"] in (cond_a, cond_b):
            score[r["condition"]][r["qid"]] = score[r["condition"]].get(r["qid"], 0) + bool(r["correct"])
            count[r["condition"]][r["qid"]] = count[r["condition"]].get(r["qid"], 0) + 1
    qids = sorted(set(score[cond_a]) & set(score[cond_b]), key=lambda q: (len(q), q))
    if not qids:
        return None
    n_shift = len(SHIFTS)
    incomplete = [q for q in qids if count[cond_a][q] != n_shift or count[cond_b][q] != n_shift]
    diffs = [score[cond_a][q] - score[cond_b][q] for q in qids]
    delta = sum(diffs) / (len(qids) * n_shift)
    rng = random.Random(seed)
    boots = sorted(
        sum(diffs[rng.randrange(len(diffs))] for _ in diffs) / (len(qids) * n_shift) for _ in range(samples)
    )
    return {
        "model": model,
        "a": cond_a,
        "b": cond_b,
        "qids": len(qids),
        "incomplete_qids": len(incomplete),
        "delta": delta,
        "ci95_low": boots[int(0.025 * samples)],
        "ci95_high": boots[int(0.975 * samples) - 1],
        "a_better_qids": sum(d > 0 for d in diffs),
        "tie_qids": sum(d == 0 for d in diffs),
        "b_better_qids": sum(d < 0 for d in diffs),
    }


def to_markdown(table: list[dict], deltas: list[dict]) -> str:
    lines = ["| model | condition | group | rows | accuracy | invalid |", "|---|---|---|---:|---:|---:|"]
    lines += [f"| {r['model']} | {r['condition']} | {r['group']} | {r['rows']} | {r['accuracy']:.4f} | {r['invalid']} |" for r in table]
    if deltas:
        lines += ["", "| model | comparison | qids | delta | 95% CI | better / tie / worse |", "|---|---|---:|---:|---|---|"]
        lines += [
            f"| {d['model']} | {d['a']} − {d['b']} | {d['qids']} | {d['delta']:+.4f} | "
            f"[{d['ci95_low']:+.4f}, {d['ci95_high']:+.4f}] | {d['a_better_qids']} / {d['tie_qids']} / {d['b_better_qids']} |"
            for d in deltas
        ]
    return "\n".join(lines) + "\n"
