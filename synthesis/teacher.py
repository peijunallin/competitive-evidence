"""Collect environment-conditioned teacher responses and select matched SFT rows."""

import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory

from .answer_extract import is_correct, judge_one
from .common import ENVIRONMENTS, add_endpoint_args, example_key, read_rows, request_answer, write_rows
from .prompts import GATE_SYSTEM, GATE_TEMPLATE


ARM_FILES = dict(zip(ENVIRONMENTS, ("ds_t1.jsonl", "ds_t2.jsonl", "ds_t3.jsonl")))


def user_prompt(context, question):
    start, template = GATE_TEMPLATE.split("<text>\n", 1)
    _, end = template.split("\n</text>", 1)
    return start + "<text>\n" + context + "\n</text>" + end.format(question=question)


def eligible(text, answer, references, finish):
    tokens = text.split()
    grams = list(zip(tokens, tokens[1:], tokens[2:], tokens[3:]))
    repeat = Counter(line.strip() for line in text.splitlines() if line.strip())
    return bool(
        finish == "stop" and answer.strip()
        and is_correct(judge_one(answer, references))
        and (not grams or len(set(grams)) / len(grams) >= 0.6)
        and max(repeat.values(), default=0) <= 5
        and not re.search(r"insert answer here|format your response as follows|never use outside knowledge", text, re.I)
    )


def distill(args):
    for row in read_rows(args.environments):
        if row["split"] != "train" or row["bucket"] not in ("b16384", "b32768"):
            raise ValueError("RQ1 SFT uses training splits at 16K and 32K")
        prompt = user_prompt(row["context"], row["question"])
        accepted = False
        for index in range(16):
            text, reasoning, finish = request_answer(
                args, GATE_SYSTEM, prompt, args.temperature, args.max_tokens,
                top_p=args.top_p, thinking=True,
            )
            target = "\n\n".join(p for p in (reasoning, text) if p)
            passed = eligible(target, text, row["answers"], finish)
            accepted |= passed
            yield {
                **{key: row[key] for key in ("dataset", "id", "bucket", "answers", "environment")},
                "teacher": args.model, "sample_index": index,
                "answer_text": text, "reasoning": reasoning, "eligible": passed,
            }
            if index >= 7 and accepted:
                break


def prepare(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    prompts = {
        (row["environment"], example_key(row)): user_prompt(row["context"], row["question"])
        for row in read_rows(args.environments)
    }
    choices = defaultdict(list)
    lengths = defaultdict(list)
    for row in read_rows(args.attempts):
        if not row["eligible"]:
            continue
        environment = row["environment"]
        if environment not in ARM_FILES:
            raise ValueError(f"Unexpected environment {environment}")
        reasoning, answer = row["reasoning"], row["answer_text"]
        target = "\n\n".join(p for p in (reasoning, answer) if p)
        target_length = len(tokenizer.encode(target, add_special_tokens=False))
        if args.thinking_view and reasoning:
            target = f"<think>\n{reasoning}\n</think>\n\n{answer}"
        prompt = prompts[environment, example_key(row)]
        messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": target}]
        formatted = tokenizer.apply_chat_template(messages, tokenize=False)
        total_length = len(tokenizer.encode(formatted, add_special_tokens=False))
        if total_length > args.max_length:
            continue
        lengths[environment].append(target_length)
        choices[environment, example_key(row)].append((target_length, {
            **{key: row[key] for key in ("teacher", "dataset", "id", "bucket", "answers", "sample_index")},
            "messages": messages, "environment": environment, "n_tokens": total_length,
        }))
    if any(not lengths[env] for env in ENVIRONMENTS):
        raise ValueError("Need eligible teacher responses in all three environments")
    p90 = {
        env: sorted(values)[math.ceil(0.9 * len(values)) - 1] for env, values in lengths.items()
    }
    eligible_by_env = {
        env: {
            key: [row for length, row in rows if length <= p90[env]]
            for (arm, key), rows in choices.items() if arm == env
        }
        for env in ENVIRONMENTS
    }
    matched = set.intersection(*(
        {key for key, rows in eligible_by_env[env].items() if rows} for env in ENVIRONMENTS
    ))
    if not matched:
        raise ValueError("No matched question–length units survived the teacher filter")
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "data"
        for environment in ENVIRONMENTS:
            rng = random.Random(f"{args.seed}/{environment}")
            write_rows(staged / ARM_FILES[environment], (
                rng.choice(eligible_by_env[environment][key]) for key in sorted(matched)
            ))
        staged.rename(output)
    print(f"{len(matched)} matched units per environment")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    sample = modes.add_parser("distill")
    add_endpoint_args(sample)
    sample.add_argument("--environments", required=True)
    sample.add_argument("--output", required=True)
    sample.add_argument("--temperature", type=float, default=0.6)
    sample.add_argument("--top-p", type=float, default=0.95)
    sample.add_argument("--max-tokens", type=int, default=16384)
    select = modes.add_parser("prepare")
    select.add_argument("--attempts", required=True)
    select.add_argument("--environments", required=True)
    select.add_argument("--output", required=True)
    select.add_argument("--tokenizer", required=True)
    select.add_argument("--max-length", type=int, required=True)
    select.add_argument("--thinking-view", action="store_true")
    select.add_argument("--seed", type=int, default=20260916)
    args = parser.parse_args()

    if args.mode == "distill":
        write_rows(args.output, distill(args))
    else:
        prepare(args)


if __name__ == "__main__":
    main()
