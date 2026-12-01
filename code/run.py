# -*- coding:utf-8 -*-
'''
@file   :run.py
@author :Floret Huacheng SONG
@time   :20/11/2025 下午2:55
@purpose: for accessing API of target LLMs
'''

"""Command-line entry point for inference, result processing, and analysis."""

import argparse
from pathlib import Path
import sys

from model import (
    _run_cli,
    canonical_model_name,
    call_api_model,
    call_local_model,
    data_generation as _data_rows,
    incomplete_characters,
    process_characters,
)


def data_generation(inpath, language):
    """Return the legacy character-keyed view of the merged workbook."""
    return dict(_data_rows(inpath, language))


def qwen_bailian_2(language, type, task, mode, input, max_retries=3, timeout=10):
    return call_api_model(
        "qwen", language, type, task, mode, input,
        max_retries=max_retries, timeout=timeout,
    )


def deepseek_bailian_2(language, type, task, mode, input, max_retries=3, timeout=10):
    return call_api_model(
        "deepseek", language, type, task, mode, input,
        max_retries=max_retries, timeout=timeout,
    )


def gpt_openrouter_2(language, type, task, mode, input, max_retries=3, timeout=10):
    return call_api_model(
        "gpt", language, type, task, mode, input,
        max_retries=max_retries, timeout=timeout,
    )


def mistral_openrouter_2(language, type, task, mode, input, max_retries=3, timeout=10):
    return call_api_model(
        "mistral", language, type, task, mode, input,
        max_retries=max_retries, timeout=timeout,
    )


def llama_openrouter_2(language, type, task, mode, input, max_retries=3, timeout=10):
    return call_api_model(
        "llama", language, type, task, mode, input,
        max_retries=max_retries, timeout=timeout,
    )


def gemma_2_27b_it(language, type, task, mode, input, max_retries=3, timeout=5):
    return call_local_model(
        "gemma", language, type, task, mode, input,
        max_retries=max_retries, retry_delay=timeout,
    )


def qwen_7b_in(language, type, task, mode, input, max_retries=3, timeout=5):
    return call_local_model(
        "qwen7bi", language, type, task, mode, input,
        max_retries=max_retries, retry_delay=timeout,
    )


def qwen_7b_cantonese(language, type, task, mode, input, max_retries=3, timeout=5):
    return call_local_model(
        "qwen7bc", language, type, task, mode, input,
        max_retries=max_retries, retry_delay=timeout,
    )


def qwen_7b(language, type, task, mode, input, max_retries=3, timeout=5):
    return call_local_model(
        "qwen7b", language, type, task, mode, input,
        max_retries=max_retries, retry_delay=timeout,
    )


def process_characters_2(language, type, task, mode, model, round_number=1, **kwargs):
    return process_characters(language, type, task, mode, model, round_number, **kwargs)


def process_characters_3(language, type, task, mode, model, round_number=3, **kwargs):
    return process_characters(language, type, task, mode, model, round_number, **kwargs)


incomplete_characters_2 = incomplete_characters
incomplete_characters_3 = incomplete_characters


def _merge_results(args):
    from data import merge_rounds, restructure_round_dict_v2

    rounds = tuple(f"round{n}" for n in sorted(set(args.rounds or (1, 2, 3))))
    for name in rounds:
        directory = args.output_dir / name
        if not directory.is_dir():
            raise FileNotFoundError(directory)
    for name in rounds:
        restructure_round_dict_v2(args.output_dir / name, legacy_qwen7b=args.legacy_qwen7b)
    merge_rounds(args.output_dir, round_names=rounds)
    print(args.output_dir / "merged_rounds.json")


def _results_path(args):
    return args.results_path or args.output_dir / "merged_rounds.json"


def _export_scores(args):
    from data import combine_freq_stroke_DeepSeek_GPT

    output = args.output or args.output_dir / "combined.xlsx"
    combine_freq_stroke_DeepSeek_GPT(
        output,
        e1_results_path=_results_path(args),
        legacy_qwen7b=args.legacy_qwen7b,
        raw_traditional_path=args.traditional_norms,
        raw_simple_path=args.simple_norms,
        **({"ori_merge_path": args.input} if args.input else {}),
    )


def _analyze_scores(args):
    from analysis import compute_model_rdm, compute_results

    path = _results_path(args)
    workbook = args.output_dir / "combined.xlsx"
    if args.results_path is None and not path.is_file() and workbook.is_file():
        path = workbook
    if args.metric == "rdm":
        matrix = compute_model_rdm(
            args.language, args.prompt_type, args.mode, args.model,
            results_path=path, correlation=args.correlation, repeat=not args.deduplicate,
            legacy_qwen7b=args.legacy_qwen7b, input_path=args.input,
        )
        print(matrix.to_string(float_format=lambda value: f"{value:.6f}"))
        return
    result = compute_results(
        args.language, args.prompt_type, args.task, args.mode, args.model,
        args.metric, not args.deduplicate, results_path=path,
        legacy_qwen7b=args.legacy_qwen7b, input_path=args.input,
    )
    print(result[0] if args.metric in {"mae", "ba"} else result)


def _plot_scores(args):
    import matplotlib

    matplotlib.use("Agg")
    from analysis import compute_model_rdm, compute_performance_grid
    from visulization import (
        plot_performance_panels, read_performance_summary, visualize_correlations, visualize_rdms,
    )

    result_path = _results_path(args)
    workbook = args.output_dir / "combined.xlsx"
    if args.results_path is None and not result_path.is_file() and workbook.is_file():
        result_path = workbook
    source = args.summary_path or result_path
    if not source.is_file():
        raise FileNotFoundError(source)
    if args.summary_path and (args.results_path or args.input):
        raise ValueError("Use --summary-path without --results-path or --input.")
    output = args.output or args.output_dir / f"{args.kind}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    models = tuple(dict.fromkeys(args.model))
    options = {
        "results_path": result_path, "repeat": not args.deduplicate,
        "legacy_qwen7b": args.legacy_qwen7b, "input_path": args.input,
    }
    if args.kind in {"correlation", "rdm"}:
        if args.summary_path:
            raise ValueError("Correlation and RDM plots require per-character ratings.")
        distances = [
            compute_model_rdm(
                args.language, args.prompt_type or "en", args.mode or "zero", model,
                correlation=args.correlation, **options,
            )
            for model in models
        ]
        if args.kind == "correlation":
            visualize_correlations(models, [1 - matrix for matrix in distances], output, show=False)
        else:
            visualize_rdms(models, distances, output, show=False)
    else:
        all_tasks = ("AoA", "familiarity", "concreteness", "imageability")
        tasks = ((args.task,) if args.task else all_tasks) if args.kind == "performance" else (args.task or "AoA",)
        metrics = ("mae", "spearman") if args.kind == "performance" else (args.kind,)
        conditions = [
            (mode, prompt_type)
            for mode in ("zero", "few") for prompt_type in ("en", "zh", "ca")
            if args.mode in (None, mode) and args.prompt_type in (None, prompt_type)
        ]
        if args.summary_path:
            if args.legacy_qwen7b:
                raise ValueError("For summary tables, specify the actual model IDs in worksheet row order.")
            scores = read_performance_summary(
                source, args.language, models, tasks, conditions, metrics, repeat=not args.deduplicate
            )
        else:
            scores = compute_performance_grid(args.language, models, tasks, conditions, **options)
        plot_performance_panels(scores, models, tasks, conditions, output, metrics=metrics, show=False)
    print(output)


def main(argv=None):
    from settings import setting

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "infer":
        return _run_cli(argv[1:])
    if "--run" in argv or "--dry-run" in argv:
        return _run_cli(argv)

    parser = argparse.ArgumentParser(description="Run and analyze the Cantonese norms experiments.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("infer", help="Preview or run the configured experiments.")
    merge = commands.add_parser("merge", help="Summarize individual runs and merge the rounds.")
    merge.add_argument("--round", dest="rounds", type=int, choices=(1, 2, 3), action="append")
    merge.set_defaults(handler=_merge_results)
    export = commands.add_parser("export", help="Export per-character scores and absolute errors.")
    export.add_argument("--output", type=Path)
    export.add_argument("--traditional-norms", type=Path)
    export.add_argument("--simple-norms", type=Path)
    export.set_defaults(handler=_export_scores)
    analyze = commands.add_parser("analyze", help="Compute a statistic from merged scores.")
    analyze.add_argument("--metric", choices=("mae", "spearman", "kendall", "pairedt", "icc", "ba", "rdm"), default="mae")
    analyze.add_argument("--correlation", choices=("pearson", "spearman"), default="spearman", help="Correlation method for the RDM.")
    analyze.set_defaults(handler=_analyze_scores)
    plot = commands.add_parser("plot", help="Plot scores or RDMs from merged results.")
    plot.add_argument("--kind", choices=("mae", "spearman", "performance", "correlation", "rdm"), default="mae")
    plot.add_argument("--correlation", choices=("pearson", "spearman"), default="spearman")
    plot.add_argument("--output", type=Path)
    plot.add_argument("--summary-path", type=Path, help="Read a legacy MAE/Spearman summary using --model order.")
    plot.set_defaults(handler=_plot_scores)

    for command in (merge, export, analyze, plot):
        command.add_argument("--output-dir", type=Path, default=Path.cwd())
        command.add_argument("--legacy-qwen7b", action="store_true")
    for command in (export, analyze, plot):
        command.add_argument("--results-path", type=Path)
        command.add_argument("--input", type=Path, help="Override the workbook.")
    models = tuple(dict.fromkeys(row[4] for row in setting))
    for command in (analyze, plot):
        command.add_argument("--model", type=canonical_model_name, choices=models, required=True,
                             action="append" if command is plot else "store")
        command.add_argument("--language", choices=("simple", "traditional"), default="simple")
        command.add_argument("--task", choices=("AoA", "familiarity", "concreteness", "imageability"), default="AoA" if command is analyze else None)
        command.add_argument("--prompt-type", choices=("en", "zh", "ca"), default="en" if command is analyze else None)
        command.add_argument("--mode", choices=("zero", "few"), default="zero" if command is analyze else None)
        command.add_argument("--deduplicate", action="store_true")

    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
