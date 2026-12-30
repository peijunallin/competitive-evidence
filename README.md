# Learning Robust Long-Context Reasoning from Competitive Evidence

Peijun Qing, Youbo Lei, Dong Yang, and Soroush Vosoughi

## Synthesize and validate competitive evidence

### Generate candidates

Takes QA records from [HotpotQA](https://hotpotqa.github.io/), [MuSiQue](https://github.com/stonybrooknlp/musique), or [2WikiMultiHopQA](https://github.com/Alab-NII/2wikimultihop). The input JSONL needs `dataset`, `id`, `question`, and `answers`. The output contains candidate passages and their validation results.

~~~bash
python -m synthesis.generate \
  --split train --questions inputs/train-questions.jsonl \
  --base-url "$TRAIN_API_BASE" --model "$TRAIN_GENERATOR" \
  --output runs/train-candidates.jsonl
~~~

Set `--base-url` to an OpenAI-compatible endpoint ending in `/v1`. Use DeepSeek-V4.1-Flash for `--split train` and Qwen3-235B-A22B-Instruct-2507 for `--split dev`. Set `OPENAI_API_KEY` if the endpoint requires authentication.

### Build matched contexts

Takes prepared passage layouts and validated candidates. Writes one context per question, length, and environment.

~~~bash
python -m synthesis.compose \
  --layouts inputs/train-layouts.jsonl \
  --candidates runs/train-candidates.jsonl \
  --output runs/train-environments.jsonl
~~~

Each layout needs `dataset`, `id`, `question`, `answers`, `split`, and `bucket`. Use `b16384` or `b32768` for SFT. The passage lists `before_block`, `after_block`, `related`, and `irrelevant` use `title` and `text`. Mark gold passages with `"role": "gold"`. Install `transformers` for token counting.

### Prepare SFT data

`distill` takes the rendered training contexts and writes teacher responses. `prepare` filters those responses and writes one aligned JSONL file per environment.

~~~bash
python -m synthesis.teacher distill \
  --base-url "$TRAIN_API_BASE" --model "$TRAIN_TEACHER" \
  --environments runs/train-environments.jsonl --output runs/teacher-attempts.jsonl

python -m synthesis.teacher prepare \
  --attempts runs/teacher-attempts.jsonl --environments runs/train-environments.jsonl \
  --tokenizer Qwen/Qwen3-4B-Instruct-2507 --max-length 34304 \
  --output runs/prepared
~~~

Set `TRAIN_TEACHER` to the endpoint's DeepSeek-V4.1-Flash model name. Set the tokenizer and sequence limit for the student model.

## Train

Each arm uses 5,276 matched training examples. We use [Megatron-SWIFT](https://github.com/modelscope/ms-swift). Point `--data-dir` to the unpacked training archive.

~~~bash
python -m sft.train \
  --base qwen-instruct --environment competitive \
  --data-dir data/full --output runs/qwen-instruct-competitive \
  --gpus 8 --verify-files
~~~

Use `--environment irrelevant` or `--environment related` for the other arms. The other bases are `qwen-thinking` and `llama-instruct`. For newly synthesized data, use `--prepared --data-dir runs/prepared` and omit `--verify-files`.

## License

The code is released under the [MIT License](LICENSE). See [data terms](data/README.md) for the preview.
