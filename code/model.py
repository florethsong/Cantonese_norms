"""Unified calls for the hosted and local models used in the experiments."""

import hashlib
import json
import os
import re
import tempfile
import time
from contextlib import contextmanager
from functools import partial
from pathlib import Path

from prompt import prompt_selection

__all__ = [
    "call_api_model", "call_local_model", "data_generation",
    "experiment_input_path", "process_characters", "incomplete_characters",
]

_DEFAULT_INPUT = Path(__file__).resolve().parents[1] / "data" / "@merged.xlsx"
_TEST_MODELS = {"qwen7b", "qwen7bi", "qwen7bc"}
_TEST_WORKBOOKS = {"traditional": "cantonese_test.xlsx", "simple": "mandarin_test.xlsx"}
# Verified traditional response forms for individual simplified test characters.
_QWEN7BC_SIMPLE_RESPONSE_FORMS = {"趋": "趨"}


def experiment_input_path(model_name, language, inpath=None):
    """Select the experiment workbook, unless the caller provides one."""
    if language not in _TEST_WORKBOOKS:
        raise ValueError("language must be 'simple' or 'traditional'.")
    if inpath is not None:
        return Path(inpath)
    if model_name in _TEST_MODELS:
        return _DEFAULT_INPUT.with_name(_TEST_WORKBOOKS[language])
    return _DEFAULT_INPUT


_API_MODELS = {
    "qwen": ("dashscope", "qwen2.5-72b-instruct"),
    "deepseek": ("dashscope", "deepseek-v3"),
    "gpt": ("openrouter", "openai/gpt-4.1-mini"),
    "mistral": ("openrouter", "mistralai/mistral-small-3.2-24b-instruct"),
    "llama": ("openrouter", "meta-llama/llama-3-70b-instruct"),
}

_API_PROVIDERS = {
    "dashscope": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "DASHSCOPE_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}

_LOCAL_MODELS = {
    "gemma": "google/gemma-2-27b-it",
    "qwen7b": "Qwen/Qwen2.5-7B",
    "qwen7bi": "Qwen/Qwen2.5-7B-Instruct",
    "qwen7bc": "hon9kon9ize/CantoneseLLMChat-v1.0-7B",
}

MODEL_ID_ALIASES = {
    "qwen7b-it": "qwen7bi",
    "qwen7b-ca": "qwen7bc",
    "qwen7b_ca": "qwen7bc",
}


def canonical_model_name(model):
    return MODEL_ID_ALIASES.get(model, model)


def _model_config(models, model_name):
    try:
        return models[model_name]
    except KeyError:
        choices = ", ".join(sorted(models))
        raise ValueError(f"Unknown model {model_name!r}. Choose from: {choices}.") from None


def _messages(language, prompt_type, task, mode, character):
    system_prompt, user_prompt = prompt_selection(
        language, prompt_type, task, mode, character
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _score_field(task):
    return "AoA" if task == "AoA" else task.capitalize()


def _validate_result(result, character, task, *, allow_missing=False):
    record = json.loads(result) if isinstance(result, str) else result
    if not isinstance(record, dict) or record.get("Character") != character:
        raise ValueError(f"Expected a JSON object for character {character!r}.")
    field = _score_field(task)
    score = record.get(field)
    if allow_missing and (
        score == "NaN" or (score is None and isinstance(record.get("RawOutput"), str))
    ):
        return record
    if type(score) is not int or not 1 <= score <= 7:
        raise ValueError(f"Expected an integer from 1 to 7 in {field}.")
    return record


def _extract_json_response(result):
    # An instruction-tuned model may append prose to a fenced or bare JSON answer.
    text = result.strip()
    fenced = re.match(
        r"```(?:json)?[ \t]*\r?\n(.*?)```",
        text, flags=re.IGNORECASE | re.DOTALL,
    )
    if fenced:
        text = fenced.group(1).strip()
    _, end = json.JSONDecoder().raw_decode(text)
    if text[end:].lstrip().startswith(("{", "[")):
        raise ValueError("Expected a single JSON rating object.")
    return text[:end]


def _run_with_retries(
    generate, character, task, max_retries, retry_delay, *,
    alternate_character=None, keep_invalid_output=False,
):
    if max_retries < 1:
        raise ValueError("max_retries must be at least 1.")
    invalid_output = None
    for attempt in range(1, max_retries + 1):
        preview = ""
        raw_output = None
        try:
            result = generate()
            if isinstance(result, str):
                raw_output = result
                preview = f" | Output: {result[:240]!r}"
                result = _extract_json_response(result)
            if alternate_character is not None:
                record = json.loads(result) if isinstance(result, str) else result
                if isinstance(record, dict) and record.get("Character") == alternate_character:
                    result = {**record, "Character": character}
            _validate_result(result, character, task)
            return result
        except Exception as error:
            if keep_invalid_output and raw_output is not None:
                invalid_output = {
                    "Character": character,
                    _score_field(task): None,
                    "RawOutput": raw_output,
                    "ValidationError": str(error),
                }
            print(f"Attempt {attempt} failed for {character!r}: {error}{preview}", flush=True)
            if attempt < max_retries:
                time.sleep(retry_delay)
    if invalid_output is not None:
        return invalid_output
    return {"Character": character, _score_field(task): "NaN"}


def call_api_model(
    model_name, language, prompt_type, task, mode, character, *, max_retries=3, timeout=10
):
    """Call qwen, deepseek, gpt, mistral, or llama through its configured API."""
    provider, model_id = _model_config(_API_MODELS, model_name)
    base_url, key_name = _API_PROVIDERS[provider]
    api_key = os.getenv(key_name)
    if not api_key:
        raise ValueError(f"Set {key_name} before calling {model_name!r}.")

    from openai import OpenAI

    messages = _messages(language, prompt_type, task, mode, character)
    extra_body = {"enable_thinking": False}
    if provider == "openrouter":
        extra_body["provider"] = {"sort": "price"}

    with OpenAI(base_url=base_url, api_key=api_key) as client:
        def generate():
            response = client.chat.completions.create(
                model=model_id,
                response_format={"type": "json_object"},
                messages=messages,
                timeout=timeout,
                temperature=0,
                top_p=1,
                extra_body=extra_body,
            )
            return response.choices[0].message.content

        return _run_with_retries(generate, character, task, max_retries, retry_delay=5)


def call_local_model(
    model_name, language, prompt_type, task, mode, character, *,
    max_retries=3, retry_delay=5,
):
    """Run gemma, qwen7b, qwen7bi, or qwen7bc through Transformers."""
    model, tokenizer = _load_local_model(model_name)
    return _call_local(
        model, tokenizer, model_name, language, prompt_type, task, mode,
        character, max_retries=max_retries, retry_delay=retry_delay,
    )


def _load_local_model(model_name):
    checkpoint = _model_config(_LOCAL_MODELS, model_name)

    print(f"[{model_name}] Importing Transformers...", flush=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[{model_name}] Loading tokenizer from {checkpoint} (cache or download)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    print(f"[{model_name}] Loading model weights from {checkpoint} (cache or download)...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=False,
        low_cpu_mem_usage=False,
        use_safetensors=True,
    )

    print(f"[{model_name}] Model loaded.", flush=True)
    return model, tokenizer


def _rating_generation_options(tokenizer, prompt_length, character, task):
    """Constrain new tokens to one complete JSON rating for the requested item."""
    field = _score_field(task)
    candidates = [
        tokenizer.encode(
            json.dumps({"Character": character, field: score}, ensure_ascii=False),
            add_special_tokens=False,
        )
        for score in range(1, 8)
    ]
    eos = tokenizer.eos_token_id
    if eos is None or any(not candidate for candidate in candidates):
        raise ValueError("The tokenizer cannot encode the rating or its end token.")

    def allowed_tokens(_batch_id, input_ids):
        output = input_ids[prompt_length:].tolist()
        next_tokens = {
            candidate[len(output)] if len(output) < len(candidate) else eos
            for candidate in candidates if candidate[:len(output)] == output
        }
        if not next_tokens:
            raise ValueError("Generated tokens do not match any valid rating.")
        return sorted(next_tokens)

    return {
        "prefix_allowed_tokens_fn": allowed_tokens,
        "max_new_tokens": max(map(len, candidates)) + 1,
    }


def _generate_local(model, tokenizer, inputs, **options):
    return model.generate(
        **inputs,
        do_sample=False,
        repetition_penalty=1.0,
        num_beams=1,
        early_stopping=False,
        no_repeat_ngram_size=0,
        num_return_sequences=1,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        **options,
    )


def _call_local(
    model, tokenizer, model_name, language, prompt_type, task, mode, character,
    *, max_retries=3, retry_delay=5,
):
    messages = _messages(language, prompt_type, task, mode, character)
    tokenizer_options = {}
    stop_options = {"eos_token_id": tokenizer.eos_token_id}
    if model_name == "gemma":
        # Gemma's template adds BOS and expects instructions in the user turn.
        content = "\n\n".join(message["content"] for message in messages)
        messages = [{"role": "user", "content": content}]
        tokenizer_options = {"add_special_tokens": False}
        stop_options = {}  # Use the checkpoint's configured stop tokens.

    def generate():
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        model_inputs = tokenizer(
            [text], return_tensors="pt", **tokenizer_options
        ).to(model.device)
        generation_options = {"max_new_tokens": 512}
        if model_name == "qwen7b":
            generation_options = _rating_generation_options(
                tokenizer, len(model_inputs.input_ids[0]), character, task
            )
        generated_ids = _generate_local(
            model, tokenizer, model_inputs, **stop_options, **generation_options
        )
        continuation_ids = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        return tokenizer.batch_decode(continuation_ids, skip_special_tokens=True)[0]

    alternate_character = None
    if model_name == "qwen7bc" and language == "simple":
        alternate_character = _QWEN7BC_SIMPLE_RESPONSE_FORMS.get(character)
    return _run_with_retries(
        generate, character, task, max_retries, retry_delay,
        alternate_character=alternate_character,
        keep_invalid_output=model_name == "qwen7bc",
    )


def normalize_familiarity_columns(data):
    """Normalize older Excel headers that omit the i after l."""
    aliases = {
        column.replace("liarity", "larity"): column
        for column in ("Familiarity", "S_Familiarity", "T_Familiarity")
        if column not in data.columns
    }
    return data.rename(columns=aliases)


def data_generation(inpath, language):
    """Return (character, gold ratings) pairs in workbook order, including repeats."""
    prefixes = {"simple": "S", "traditional": "T"}
    if language not in prefixes:
        raise ValueError("language must be 'simple' or 'traditional'.")

    import pandas as pd

    prefix = prefixes[language]
    character_column = f"{prefix}_Character"
    ratings = ("AoA", "Familiarity", "Concreteness", "Imageability")
    data = normalize_familiarity_columns(pd.read_excel(inpath, dtype={character_column: str}))
    column_by_rating = {rating: f"{prefix}_{rating}" for rating in ratings}
    required = {character_column, *column_by_rating.values()}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing columns in {inpath}: {', '.join(sorted(missing))}.")
    return [
        (
            row[character_column],
            {f"gold_{rating}": row[column] for rating, column in column_by_rating.items()},
        )
        for _, row in data.dropna(subset=[character_column]).iterrows()
    ]


def _validate_model(model_name):
    if model_name not in _API_MODELS and model_name not in _LOCAL_MODELS:
        choices = ", ".join(sorted(_API_MODELS.keys() | _LOCAL_MODELS.keys()))
        raise ValueError(f"Unknown model {model_name!r}. Choose from: {choices}.")


@contextmanager
def _checkpoint_lock(checkpoint):
    # Keep the lock file so concurrent processes always lock the same file.
    with checkpoint.with_suffix(".lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Checkpoint is already in use: {checkpoint}") from error
        yield


def _input_signature(rows):
    ordered_rows = json.dumps(rows, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(ordered_rows.encode("utf-8")).hexdigest()


def _inference_characters(row_characters, language):
    return list(dict.fromkeys(row_characters)) if language == "simple" else row_characters


def _write_atomic(path, write):
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as output:
        temporary = Path(output.name)
        try:
            write(output)
            output.close()
            temporary.replace(path)
        finally:
            output.close()
            temporary.unlink(missing_ok=True)


def _write_jsonl(path, records):
    def write(output):
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")

    _write_atomic(path, write)


def _align_timings(path, count):
    timings = []
    if path.exists():
        for line in path.read_bytes().splitlines()[:count]:
            try:
                elapsed = json.loads(line)
            except (ValueError, UnicodeError):
                elapsed = None
            timings.append(elapsed if type(elapsed) in (int, float) else None)
    timings.extend([None] * (count - len(timings)))
    _write_jsonl(path, timings)


def _run_batch(
    checkpoint, row_characters, records, settings, *, resume, local_loader=None,
    gpu_batch_size=1, batch_scorer=None,
):
    from tqdm import tqdm

    language, task, prompt_type, mode, model_name = settings
    characters = _inference_characters(row_characters, language)
    field = _score_field(task)
    results = [
        _validate_result(record, character, task, allow_missing=True)
        for record, character in zip(records, characters)
    ]
    remaining = characters[len(records):]
    failed = [
        index for index, result in enumerate(results)
        if result[field] == "NaN" and not isinstance(result.get("RawOutput"), str)
    ]
    time_path = checkpoint.parent / "times" / checkpoint.name
    time_path.parent.mkdir(parents=True, exist_ok=True)
    if resume:
        _align_timings(time_path, len(records))
    if remaining or failed:
        if model_name in _LOCAL_MODELS:
            model, tokenizer = (local_loader or _load_local_model)(model_name)
            call_model = partial(_call_local, model, tokenizer, model_name)
        else:
            call_model = partial(call_api_model, model_name)

        def score_group(group):
            if batch_scorer is not None:
                return batch_scorer(model, tokenizer, language, prompt_type, task, mode, group)
            return [call_model(language, prompt_type, task, mode, group[0])]

        if failed:
            with tqdm(total=len(failed), desc="Retrying missing ratings") as progress:
                for start in range(0, len(failed), gpu_batch_size):
                    indices = failed[start:start + gpu_batch_size]
                    group = [characters[index] for index in indices]
                    for index, character, result in zip(indices, group, score_group(group), strict=True):
                        results[index] = _validate_result(result, character, task, allow_missing=True)
                        records[index] = result
                    _write_jsonl(checkpoint, records)
                    progress.update(len(group))

    if remaining:
        with (
            checkpoint.open("a" if resume else "x", encoding="utf-8") as output,
            time_path.open("a" if resume else "w", encoding="utf-8") as timings,
            tqdm(total=len(remaining), desc="Processing characters") as progress,
        ):
            for offset in range(0, len(remaining), gpu_batch_size):
                group = remaining[offset:offset + gpu_batch_size]
                start = time.perf_counter()
                generated = score_group(group)
                elapsed = (time.perf_counter() - start) / len(group)
                for character, result in zip(group, generated, strict=True):
                    record = _validate_result(result, character, task, allow_missing=True)
                    output.write(json.dumps(result, ensure_ascii=False) + "\n")
                    output.flush()
                    results.append(record)
                    timings.write(json.dumps(elapsed) + "\n")
                    timings.flush()
                progress.update(len(group))
    elif not resume:
        checkpoint.touch(exist_ok=False)

    if resume and not remaining and not failed:
        print(f"[{model_name}] Checkpoint already complete ({len(records)} records).", flush=True)

    if len(characters) != len(row_characters):
        by_character = dict(zip(characters, results))
        results = [by_character[character].copy() for character in row_characters]
    summary = checkpoint.with_suffix(".json")
    _write_atomic(summary, lambda output: json.dump(results, output, ensure_ascii=False, indent=2))
    return results


def _read_experiment_rows(model, language, inpath):
    path = experiment_input_path(model, language, inpath)
    print(f"[{model}] Reading workbook: {path}", flush=True)
    rows = data_generation(path, language)
    print(f"[{model}] Read {len(rows)} rows.", flush=True)
    return rows


def process_characters(
    language, type, task, mode, model, round_number, *,
    inpath=None, output_dir=None, local_loader=None, gpu_batch_size=1, batch_scorer=None,
):
    """Run one round and return scores in workbook order, including repeats."""
    _validate_model(model)
    if isinstance(round_number, bool) or not isinstance(round_number, int) or round_number not in (1, 2, 3):
        raise ValueError("round_number must be 1, 2, or 3.")
    settings = (language, task, type, mode, model)
    root = Path(output_dir) if output_dir is not None else Path.cwd()
    directory = root / f"round{round_number}"
    checkpoint = (directory / ("_".join(settings) + ".jsonl")).resolve()
    rows = _read_experiment_rows(model, language, inpath)
    row_characters = [character for character, _ in rows]
    directory.mkdir(parents=True, exist_ok=True)
    with _checkpoint_lock(checkpoint):
        if checkpoint.exists():
            raise FileExistsError(
                f"Checkpoint already exists. Resume it with incomplete_characters: {checkpoint}"
            )
        checkpoint.with_suffix(".input.sha256").write_text(
            _input_signature(rows), encoding="ascii"
        )
        return _run_batch(
            checkpoint, row_characters, [], settings, resume=False, local_loader=local_loader,
            gpu_batch_size=gpu_batch_size, batch_scorer=batch_scorer,
        )


def incomplete_characters(
    incompath, *, inpath=None, local_loader=None, gpu_batch_size=1, batch_scorer=None,
):
    """Retry saved missing ratings and process the rows after the checkpoint."""
    checkpoint = Path(incompath).resolve()
    settings = checkpoint.stem.split("_")
    if checkpoint.suffix != ".jsonl" or len(settings) != 5 or checkpoint.stem.endswith("+"):
        raise ValueError(
            "Use the original checkpoint named language_task_type_mode_model.jsonl."
        )
    language, task, _, _, model = settings
    _validate_model(model)
    with _checkpoint_lock(checkpoint):
        rows = _read_experiment_rows(model, language, inpath)
        signature = _input_signature(rows)
        signature_path = checkpoint.with_suffix(".input.sha256")
        if signature_path.exists() and signature_path.read_text(encoding="ascii") != signature:
            raise ValueError("Input rows or their order differ from the original run.")
        row_characters = [character for character, _ in rows]
        characters = _inference_characters(row_characters, language)
        records, needs_newline, tail_offset = _read_checkpoint(checkpoint, characters, task)
        if not signature_path.exists():
            signature_path.write_text(signature, encoding="ascii")
        if tail_offset is not None:
            with checkpoint.open("r+b") as output:
                output.truncate(tail_offset)
        elif needs_newline and len(records) < len(characters):
            with checkpoint.open("a", encoding="utf-8") as output:
                output.write("\n")
        return _run_batch(
            checkpoint, row_characters, records, settings, resume=True, local_loader=local_loader,
            gpu_batch_size=gpu_batch_size, batch_scorer=batch_scorer,
        )


def _read_checkpoint(checkpoint, characters, task):
    records = []
    needs_newline = False
    offset = 0
    with checkpoint.open("rb") as source:
        for number, line in enumerate(source, 1):
            start = offset
            offset += len(line)
            needs_newline = not line.endswith(b"\n")
            try:
                text = line.decode("utf-8-sig" if number == 1 else "utf-8")
                if not text.strip():
                    continue
                record = json.loads(text)
            except (json.JSONDecodeError, UnicodeError) as error:
                if needs_newline:
                    return records, False, start
                raise ValueError(f"{checkpoint}, line {number}: {error}") from error
            if len(records) >= len(characters):
                raise ValueError("The checkpoint has more records than the input workbook.")
            try:
                _validate_result(record, characters[len(records)], task, allow_missing=True)
            except ValueError as error:
                raise ValueError(f"{checkpoint}, line {number}: {error}") from error
            records.append(record)
    return records, needs_newline, None


def _run_cli(argv=None, *, batch_scorer=None):
    import argparse
    from settings import setting

    parser = argparse.ArgumentParser(description="Run the Cantonese norms experiments.")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--run", action="store_true", help="Run the selected experiments.")
    action.add_argument("--dry-run", action="store_true", help="List selected jobs without inference.")
    models = ("gemma",) if batch_scorer is not None else tuple(_API_MODELS) + tuple(_LOCAL_MODELS)
    languages = ("traditional", "simple")
    prompt_types = ("en", "zh", "ca")
    tasks = ("AoA", "imageability", "concreteness", "familiarity")
    modes = ("zero", "few")
    rounds = (1, 2, 3)
    parser.add_argument("--model", action="append", choices=models)
    parser.add_argument("--language", action="append", choices=languages)
    parser.add_argument("--prompt-type", action="append", choices=prompt_types)
    parser.add_argument("--task", action="append", choices=tasks)
    parser.add_argument("--mode", action="append", choices=modes)
    parser.add_argument("--round", dest="round_numbers", type=int, action="append", choices=rounds)
    parser.add_argument("--input", type=Path, help="Override the workbook for all selected jobs.")
    parser.add_argument("--output-dir", type=Path, default=Path.cwd())
    parser.add_argument("--resume", action="store_true", help="Resume existing checkpoints.")
    parser.add_argument("--batch-size", type=int, help="Experiments per server batch.")
    parser.add_argument("--batch-index", type=int, help="One-based batch number after filtering.")
    if batch_scorer is not None:
        parser.add_argument("--gpu-batch-size", type=int, default=4, help="Characters per GPU generation.")
    args = parser.parse_args(argv)
    gpu_batch_size = getattr(args, "gpu_batch_size", 1)
    if gpu_batch_size < 1:
        parser.error("--gpu-batch-size must be positive.")

    groups = (
        args.language or languages, args.prompt_type or prompt_types, args.task or tasks,
        args.mode or modes, args.model or models, args.round_numbers or rounds,
    )
    jobs = list(dict.fromkeys(
        tuple(row) for row in setting
        if all(value in group for value, group in zip(row, groups))
    ))
    if (args.batch_size is None) != (args.batch_index is None):
        parser.error("--batch-size and --batch-index must be used together.")
    if args.batch_size is not None:
        if args.batch_size < 1 or args.batch_index < 1:
            parser.error("--batch-size and --batch-index must be positive.")
        total_jobs = len(jobs)
        total_batches = (total_jobs + args.batch_size - 1) // args.batch_size
        if args.batch_index > total_batches:
            parser.error(f"Batch {args.batch_index} is out of range ({total_batches} batches).")
        start = (args.batch_index - 1) * args.batch_size
        jobs = jobs[start:start + args.batch_size]
        print(f"Batch {args.batch_index}/{total_batches} ({total_jobs} selected jobs)")

    loaded_name = None
    loaded_model = None

    def load_local(model_name):
        nonlocal loaded_name, loaded_model
        if loaded_name != model_name:
            loaded_model = None
            loaded_model = _load_local_model(model_name)
            loaded_name = model_name
        return loaded_model

    print(f"{len(jobs)} jobs")
    for language, prompt_type, task, mode, model, round_number in jobs:
        filename = f"{language}_{task}_{prompt_type}_{mode}_{model}.jsonl"
        checkpoint = args.output_dir / f"round{round_number}" / filename
        print(checkpoint, flush=True)
        if args.dry_run:
            continue
        if args.resume and checkpoint.exists():
            incomplete_characters(
                checkpoint, inpath=args.input, local_loader=load_local,
                gpu_batch_size=gpu_batch_size, batch_scorer=batch_scorer,
            )
        else:
            process_characters(
                language, prompt_type, task, mode, model, round_number,
                inpath=args.input, output_dir=args.output_dir,
                local_loader=load_local,
                gpu_batch_size=gpu_batch_size, batch_scorer=batch_scorer,
            )


if __name__ == "__main__":
    _run_cli()


