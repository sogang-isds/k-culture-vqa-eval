"""Command line entry point: `kvqa-eval {prompts,run,report}`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .data import HF_REPO, load_items
from .prompts import CONDITIONS, DEFAULT_CONDITIONS, SHIFTS, build_prompt


def _csv(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def _conditions(value: str) -> list[str]:
    conds = _csv(value)
    bad = [c for c in conds if c not in CONDITIONS]
    if bad:
        raise argparse.ArgumentTypeError(f"unknown condition(s) {bad}; choose from {sorted(CONDITIONS)}")
    return conds


def _temperature(value: str) -> float | None:
    return None if value.lower() == "none" else float(value)


def cmd_prompts(args) -> None:
    items = load_items(args.data)[: args.limit]
    for item in items:
        for condition in args.conditions:
            for shift in SHIFTS:
                prompt, gold = build_prompt(item, condition, shift)
                print(json.dumps({"qid": item.qid, "condition": condition, "shift": shift, "gold": gold, "prompt": prompt}, ensure_ascii=False))


def cmd_run(args) -> None:
    from .client import BackendError, ChatClient
    from .evaluate import run

    items = load_items(args.data)[: args.limit]
    client = ChatClient(
        model=args.model,
        base_url=args.base_url,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_tokens_field=args.max_tokens_field,
        extra_body=json.loads(args.extra_body) if args.extra_body else None,
        server_wait=args.server_wait,
    )
    name = args.name or args.model
    print(f"{name}: {len(items)} items x {len(args.conditions)} conditions x {len(SHIFTS)} shifts -> {args.out}")
    try:
        n = run(items, client.complete, name, Path(args.out), args.conditions, workers=args.workers)
    except BackendError as e:
        sys.exit(f"error: {e}")
    print(f"done: {n} new rows")


def cmd_report(args) -> None:
    from .report import accuracy_table, paired_delta, read_results, to_markdown

    rows = read_results([Path(p) for p in args.results])
    table = accuracy_table(rows)
    deltas = []
    if args.compare:
        a, b = _csv(args.compare)
        for i, model in enumerate(sorted({r["model"] for r in rows})):
            d = paired_delta(rows, model, a, b, samples=args.bootstrap, seed=args.seed + i)
            if d:
                deltas.append(d)
    if args.json:
        json.dump({"accuracy": table, "paired": deltas}, sys.stdout, ensure_ascii=False, indent=2)
        print()
    else:
        sys.stdout.write(to_markdown(table, deltas))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="kvqa-eval", description="K-Culture-VQA evaluation")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--data", default=HF_REPO, help=f"local dataset dir or Hub repo id (default {HF_REPO})")
        sp.add_argument("--conditions", type=_conditions, default=list(DEFAULT_CONDITIONS),
                        help=f"comma-separated, from {sorted(CONDITIONS)} (default: {','.join(DEFAULT_CONDITIONS)})")
        sp.add_argument("--limit", type=int, default=None, help="use only the first N items")

    sp = sub.add_parser("prompts", help="print every prompt as JSONL (for auditing)")
    common(sp)
    sp.set_defaults(func=cmd_prompts)

    sp = sub.add_parser("run", help="evaluate a model through an OpenAI-compatible endpoint")
    common(sp)
    sp.add_argument("--model", required=True, help="model name sent to the server")
    sp.add_argument("--name", help="label stored in results (default: --model)")
    sp.add_argument("--base-url", default="http://localhost:8000/v1")
    sp.add_argument("--out", required=True, help="results JSONL (appended; re-run to resume)")
    sp.add_argument("--workers", type=int, default=4)
    sp.add_argument("--temperature", type=_temperature, default=0.0, help="'none' to omit")
    sp.add_argument("--max-tokens", type=int, default=32)
    sp.add_argument("--max-tokens-field", default="max_tokens", help="e.g. max_completion_tokens for newer OpenAI models")
    sp.add_argument("--server-wait", type=float, default=120,
                    help="seconds to keep retrying while the server is unreachable, e.g. restarting (default 120)")
    sp.add_argument("--extra-body", help='JSON merged into the request, e.g. \'{"chat_template_kwargs":{"enable_thinking":false}}\'')
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("report", help="accuracy tables and paired bootstrap CIs")
    sp.add_argument("results", nargs="+")
    sp.add_argument("--compare", default="image_dialogue,dialogue", help="A,B: report accuracy(A) - accuracy(B)")
    sp.add_argument("--bootstrap", type=int, default=20000)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_report)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
