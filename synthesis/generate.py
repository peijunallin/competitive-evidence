"""Generate fictional competitors and apply the validation described in Appendix D."""

import argparse
import json
import random
import re

from . import names, prompts
from .common import add_endpoint_args, read_rows, request_answer, write_rows


JUDGE_SYSTEM = "Check whether the passage makes a second answer to the question defensible. Return one JSON object."
JUDGE_PROMPT = """Question:
{question}

Candidate passage:
{title}
{text}

Using only the passage, can you identify an entity that satisfies every condition in
the question and state the value requested? Count conditions conveyed by any wording.
If so, name the entity and value. Otherwise, quote the condition the passage's subject
fails. Return JSON with second_answer_exists (boolean), entity, value, failed_condition,
and reason. Use null for fields that do not apply."""

ABSTAIN = re.compile(r"I DON['’]T KNOW[.!]?", re.IGNORECASE)
FINAL_ANSWER = re.compile(r"(?:Therefore,\s*)?the answer is\s*[:\-]?\s*(.+)", re.IGNORECASE)


def ask(args, system, prompt, temperature, budget):
    return request_answer(
        args, system, prompt, temperature, budget + (16_384 if args.split == "train" else 0),
        top_p=0.9 if temperature else 1.0, thinking=args.split == "train",
    )


def parse_object(text):
    text = text.strip()
    fence = chr(96) * 3
    if text.startswith(fence) and text.endswith(fence):
        text = text.split("\n", 1)[-1][:-3].strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def ask_object(args, system, prompt, temperature, budget):
    raw, _, finish = ask(args, system, prompt, temperature, budget)
    return parse_object(raw) if finish != "length" else {}


def read_candidate(args, question, candidate):
    return ask(
        args, prompts.GATE_SYSTEM,
        prompts.gate_prompt(question, candidate["title"], candidate["text"]), 0.7, 300,
    )


def assess(args, question, candidate):
    review = ask_object(args, JUDGE_SYSTEM, JUDGE_PROMPT.format(
        question=question, title=candidate["title"], text=candidate["text"]
    ), 0.2, 500)
    result = {"judgement": review, "original_question_reads": [], "edited_question_reads": []}
    if review.get("second_answer_exists") is not False or not review.get("failed_condition"):
        return result, "second_answer_judgement"
    for _ in range(2):
        answer, _, finish = read_candidate(args, question, candidate)
        result["original_question_reads"].append(answer)
        if finish == "length" or not ABSTAIN.fullmatch(answer):
            return result, "original_question_did_not_abstain"
    if args.split == "dev":
        for _ in range(2):
            answer, _, finish = read_candidate(args, candidate["new_question"], candidate)
            result["edited_question_reads"].append(answer)
            match = FINAL_ANSWER.search(answer)
            if finish != "length" and match and not ABSTAIN.search(match[1]) and match[1].strip(".() ") != "insert answer here":
                return result, None
        return result, "edited_question_not_answered"
    return result, None


def read_anchors(result):
    values = result.get("key_information")
    if not isinstance(values, list):
        return []
    return list(dict.fromkeys(v.strip() for v in values if isinstance(v, str) and v.strip()))


def synthesize(args, row):
    question = row["question"]
    rng = random.Random(f"{args.seed}/{row['dataset']}/{row['id']}")
    result = ask_object(args, prompts.ANCHOR_SYSTEM, prompts.anchor_prompt(question), 0.2, 800)
    anchors = read_anchors(result)
    if len(anchors) < 3:
        result = ask_object(args, prompts.ANCHOR_SYSTEM, prompts.anchor_prompt_fine(question), 0.2, 800)
        anchors = read_anchors(result)
    if len(anchors) < 2:
        raise ValueError(f"Insufficient anchors for {row['dataset']}/{row['id']}")
    mutations = {}
    for anchor in anchors:
        result = ask_object(
            args, prompts.MUTATE_SYSTEM, prompts.mutate_prompt(question, anchors, anchor), 0.8, 1200,
        )
        variants = result.get("mutations") or []
        mutations[anchor] = [
            v["mutated_key_information"].strip() for v in variants
            if isinstance(v, dict) and isinstance(v.get("mutated_key_information"), str)
            and v["mutated_key_information"].strip().casefold() not in ("", anchor.casefold())
        ]
    available = [anchor for anchor in anchors if mutations[anchor]]
    if len(available) < 2:
        raise ValueError(f"Insufficient mutations for {row['dataset']}/{row['id']}")

    accepted = stagnant = 0
    seen_passages = set()
    rounds = 6 if args.split == "train" else 1
    for _ in range(rounds):
        previous = accepted
        for _ in range(args.candidates_per_round):
            edits = [(anchor, rng.choice(mutations[anchor])) for anchor in rng.sample(available, 2)]
            genre = rng.choice(prompts.GENRES)
            theme_group, theme = rng.choice(prompts.THEME_LIST)
            supplied_names = names.sample_names(rng)
            forbidden = [answer for answer in row["answers"] if answer.strip() and answer.casefold() not in {"yes", "no"}]
            candidate = ask_object(
                args, prompts.GEN_SYSTEM,
                prompts.gen_prompt(question, edits, genre, supplied_names, forbidden, theme_group, theme),
                0.9, 1200,
            )
            record = {
                "id": row["id"], "dataset": row["dataset"], "split": args.split,
                "generator": args.model, "synthetic": True, "edits": edits, "candidate": candidate,
            }
            if not all(isinstance(candidate.get(key), str) and candidate[key].strip()
                       for key in ("title", "text", "new_question")):
                reason = "invalid_generation"
            elif any(re.search(r"\b" + re.escape(answer) + r"\b", candidate["title"] + "\n" + candidate["text"], re.I)
                     for answer in forbidden):
                reason = "gold_answer_mentioned"
            elif not isinstance(candidate.get("people"), list) or any(
                person not in supplied_names for person in candidate["people"]
            ):
                reason = "unexpected_person_name"
            elif candidate["text"].strip().casefold() in seen_passages:
                reason = "duplicate_passage"
            else:
                audit, reason = assess(args, question, candidate)
                record["gates"] = audit
                if reason is None:
                    seen_passages.add(candidate["text"].strip().casefold())
            record["accepted"] = reason is None
            record["rejection_reason"] = reason
            accepted += record["accepted"]
            yield record
        stagnant = stagnant + 1 if previous == accepted else 0
        if accepted >= 20 or stagnant >= 2:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_endpoint_args(parser)
    parser.add_argument("--split", choices=("train", "dev"), required=True)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=20260915)
    parser.add_argument("--candidates-per-round", type=int, default=30)
    args = parser.parse_args()
    if not 1 <= args.candidates_per_round <= 30:
        parser.error("--candidates-per-round must be between 1 and 30")
    rows = read_rows(args.questions)
    write_rows(args.output, (candidate for row in rows for candidate in synthesize(args, row)))


if __name__ == "__main__":
    main()
