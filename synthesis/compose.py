"""Render matched environments from prepared passage layouts and accepted candidates."""

import argparse
from collections import defaultdict

from .common import ENVIRONMENTS, example_key, read_rows, write_rows


BUCKET_LIMITS = {"b08192": 8192, "b16384": 16384, "b32768": 32768, "b65536": 65536}


def render(passages):
    return "\n\n".join(
        f"Passage {index}:\n{p['title']}\n{p['text']}" for index, p in enumerate(passages, 1)
    )


def take_competitors(pool, target, count, tolerance):
    chosen = []
    for candidate in pool:
        if count(render([*chosen, candidate])) <= target + tolerance:
            chosen.append(candidate)
        if abs(count(render(chosen)) - target) <= tolerance:
            return chosen
    raise ValueError("Insufficient accepted whole passages for the matched competitive block")


def compose(row, pool, count, block_tolerance, depth_tolerance):
    before, after = row["before_block"], row["after_block"]
    native = row["related"]
    target = count(render(native))
    tolerance = max(1, round(target * block_tolerance))
    blocks = {
        "irrelevant": row["irrelevant"],
        "related": native,
        "competitive": take_competitors(pool, target, count, tolerance),
    }
    if not before and not after:
        raise ValueError("The shared layout must contain gold passages")
    if not any(p.get("role") == "gold" for p in [*before, *after]):
        raise ValueError("Mark the shared gold passages with role=gold")
    indexed = {}
    upper = BUCKET_LIMITS[row["bucket"]]
    for environment, block in blocks.items():
        block_tokens = count(render(block))
        if abs(block_tokens - target) > tolerance:
            raise ValueError(f"{environment} block has {block_tokens} tokens, expected {target} ± {tolerance}")
        passages = [*before, *block, *after]
        context = render(passages)
        total = count(context)
        if not 0.90 * upper <= total <= upper:
            raise ValueError(f"{environment} context has {total} tokens, outside the target bucket")
        indexed[environment] = {
            "context": context,
            "context_tokens": total,
            "block_tokens": block_tokens,
            "gold_depths": [
                count(render(passages[:i])) / total
                for i, p in enumerate(passages) if p.get("role") == "gold"
            ],
        }
    for environment in ENVIRONMENTS:
        depths = indexed[environment]["gold_depths"]
        reference = indexed["related"]["gold_depths"]
        if len(depths) != len(reference) or any(abs(x - y) > depth_tolerance for x, y in zip(depths, reference)):
            raise ValueError(f"{environment} gold positions differ from the shared placement")
        yield {
            **{key: row[key] for key in ("dataset", "id", "bucket", "question", "answers", "split")},
            "environment": environment,
            **indexed[environment],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layouts", required=True)
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--tokenizer", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--block-tolerance", type=float, default=0.02)
    parser.add_argument("--depth-tolerance", type=float, default=0.005)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False))

    pool = defaultdict(list)
    for row in read_rows(args.candidates):
        if row["accepted"]:
            candidate = row["candidate"]
            pool[(row["split"], row["dataset"], str(row["id"]))].append(
                {"title": candidate["title"], "text": candidate["text"], "role": "competitor"}
            )

    def render_all():
        seen = set()
        for row in read_rows(args.layouts):
            key = example_key(row)
            if key in seen:
                raise ValueError(f"Duplicate layout for {key}")
            seen.add(key)
            candidates = pool[(row["split"], *key[:2])]
            yield from list(compose(row, candidates, count, args.block_tolerance, args.depth_tolerance))

    write_rows(args.output, render_all())


if __name__ == "__main__":
    main()
