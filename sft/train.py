"""Validate matched data and launch one main-experiment SFT arm."""

import argparse
from collections import Counter
import hashlib
import json
from math import ceil
import os
from pathlib import Path
import shlex
import subprocess

from synthesis.common import ENVIRONMENTS, example_key, read_rows


ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "qwen-instruct": ("Qwen/Qwen3-4B-Instruct-2507", "data"),
    "qwen-thinking": ("Qwen/Qwen3-4B-Thinking-2507", "data_qwen3think"),
    "llama-instruct": ("meta-llama/Llama-3.1-8B-Instruct", "data_llama31"),
}


def validate_view(data_dir, view, manifest, flat=False):
    keys_by_arm = {}
    paths = {}
    for environment, details in view["environments"].items():
        relative = Path(details["file"])
        path = data_dir / (relative.name if flat else relative)
        paths[environment] = path
        keys = set()
        counts = Counter()
        for row in read_rows(path):
            key = example_key(row)
            messages = row["messages"]
            if key in keys or [m["role"] for m in messages] != ["user", "assistant"]:
                raise ValueError(f"Duplicate or malformed conversation for {key} in {path}")
            if not all(m["content"].strip() for m in messages):
                raise ValueError(f"Empty message for {key} in {path}")
            if not 0 < row["n_tokens"] <= view["max_sequence_length"]:
                raise ValueError(f"Invalid sequence length for {key} in {path}")
            keys.add(key)
            counts[row["bucket"]] += 1
        if not keys:
            raise ValueError(f"No training rows in {path}")
        if not flat and (counts != Counter(manifest["expected_bucket_counts"]) or len(keys) != details["rows"]):
            raise ValueError(f"Unexpected main-experiment counts for {path}: {dict(counts)}")
        keys_by_arm[environment] = keys

    if any(keys != keys_by_arm["related"] for keys in keys_by_arm.values()):
        raise ValueError("The three training arms have different question–length units")
    return paths, len(keys_by_arm["related"])


def verify_files(data_dir, view):
    for details in view["environments"].values():
        path = data_dir / details["file"]
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        if path.stat().st_size != details["bytes"] or digest.hexdigest() != details["sha256"]:
            raise ValueError(f"File differs from the frozen release manifest: {path}")


def command(args, checkpoint, max_length, dataset, save_steps):
    return [
        "megatron", "sft",
        "--model", args.model or checkpoint,
        "--dataset", str(dataset),
        "--output_dir", args.output,
        "--optimizer", "adam",
        "--torch_dtype", "bfloat16",
        "--finetune", "true",
        "--loss_scale", "last_round",
        "--calculate_per_token_loss", "true",
        "--add_non_thinking_prefix", "false",
        "--packing", "false",
        "--truncation_strategy", "delete",
        "--max_length", str(max_length),
        "--split_dataset_ratio", "0",
        "--dataset_shuffle", "true",
        "--train_dataloader_shuffle", "true",
        "--micro_batch_size", "1",
        "--global_batch_size", "32",
        "--lr", "6e-6",
        "--min_lr", "6e-7",
        "--lr_decay_style", "cosine",
        "--lr_warmup_fraction", "0.03",
        "--weight_decay", "0.1",
        "--num_train_epochs", "2",
        "--save_steps", str(save_steps),
        "--save_safetensors", "true",
        "--tensor_model_parallel_size", "1",
        "--pipeline_model_parallel_size", "1",
        "--context_parallel_size", "1",
        "--sequence_parallel", "true",
        "--recompute_granularity", "full",
        "--recompute_method", "uniform",
        "--recompute_num_layers", "1",
        "--attention_backend", "flash",
        "--cross_entropy_loss_fusion", "true",
        "--seed", "42",
        "--data_seed", "42",
        "--report_to", "tensorboard",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", choices=MODELS, required=True)
    parser.add_argument("--environment", choices=ENVIRONMENTS, required=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "full")
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", help="Optional local path to the selected base checkpoint")
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--preview", action="store_true", help="Validate the included triplet and print the command")
    parser.add_argument("--prepared", action="store_true", help="Train on a matched dataset from the prepare step")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify-files", action="store_true", help="Compare the full data files against their release digests")
    args = parser.parse_args()
    if args.gpus < 1 or 32 % args.gpus:
        parser.error("Single-node GPU count must divide the global batch size of 32")
    if args.preview and args.base != "qwen-instruct":
        parser.error("The included preview uses the Qwen Instruct view")
    if args.preview and args.prepared:
        parser.error("Choose either the included preview or newly prepared data")
    if (args.preview or args.prepared) and args.verify_files:
        parser.error("--verify-files applies to full data")
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text())
    checkpoint, subdir = MODELS[args.base]
    view = manifest["views"][subdir]
    directory = ROOT / "data" / "preview" if args.preview else args.data_dir
    if args.verify_files:
        verify_files(directory, view)
    datasets, count = validate_view(directory, view, manifest, flat=args.preview or args.prepared)
    if args.prepared and count < 32 and not args.dry_run:
        parser.error("Prepared training data needs at least one full global batch")
    save_steps = ceil(count / 32) if args.prepared else 165
    cmd = command(args, checkpoint, view["max_sequence_length"], datasets[args.environment], save_steps)
    print(f"{count} matched rows per arm")
    print(f"NPROC_PER_NODE={args.gpus} {shlex.join(cmd)}", flush=True)
    if not (args.dry_run or args.preview):
        subprocess.run(cmd, check=True, env={**os.environ, "NPROC_PER_NODE": str(args.gpus)})


if __name__ == "__main__":
    main()
