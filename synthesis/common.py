"""JSONL I/O and the chat interface shared by synthesis and distillation."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen


ENVIRONMENTS = ("irrelevant", "related", "competitive")


def read_rows(path):
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.close()
            os.link(temporary, path)
        finally:
            temporary.unlink()


def example_key(row):
    return row["dataset"], str(row["id"]), row["bucket"]


def add_endpoint_args(parser):
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible API root ending in /v1")
    parser.add_argument("--model", required=True)


def request_answer(args, system, prompt, temperature, max_tokens, *, top_p=0.95, thinking=False):
    body = {
        "model": args.model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }
    if thinking:
        body["chat_template_kwargs"] = {"thinking": True}
    headers = {"Content-Type": "application/json"}
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = Request(
        args.base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers=headers,
        method="POST",
    )
    with urlopen(request, timeout=900) as response:
        choice = json.load(response)["choices"][0]
    message = choice["message"]
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content") or ""
    if "</think>" in content:
        embedded_reasoning, content = content.rsplit("</think>", 1)
        reasoning = reasoning or embedded_reasoning.removeprefix("<think>").strip()
    return content.strip(), reasoning.strip(), choice.get("finish_reason")
