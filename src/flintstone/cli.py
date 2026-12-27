"""Command-line interface for FlintStone (`flintstone download|generate|publish|serve`)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

from flintstone.hub import (
    BASE_MODEL_ID,
    FLINTSTONE_ADAPTER_REPOS,
    ensure_adapters_downloaded,
    publish_dataset_to_hub,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flintstone",
        description=(
            "FlintStone: 5-LoRA Qwen3.5-4B Synthetic Pre-Training Data Forge "
            "(SYNTH + RLVR Q->I->A + Calibrated Stenographic Reasoning)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. `flintstone download`
    p_dl = sub.add_parser(
        "download",
        help="Download all 5 essobi/FlintStone-4B-* LoRA adapters from Hugging Face Hub.",
    )
    p_dl.add_argument("--cache-dir", type=Path, default=None)
    p_dl.add_argument("--revision", default="main")

    # 2. `flintstone generate`
    p_gen = sub.add_parser(
        "generate",
        help="Synthesize verified pre-training data with vLLM and optionally upload to Hugging Face Hub.",
    )
    p_gen.add_argument(
        "--mode",
        choices=("synth_steno", "grounded_qia", "standalone_qia", "all"),
        default="all",
        help="Generation track(s) to run (default: all).",
    )
    p_gen.add_argument("--num-records", type=int, default=48)
    p_gen.add_argument("--seeds", type=Path, default=None, help="Optional custom JSONL seed file.")
    p_gen.add_argument("--out-dir", type=Path, required=True, help="Output bundle directory.")
    p_gen.add_argument("--seed", type=int, default=20261227)
    p_gen.add_argument(
        "--english-only",
        action="store_true",
        help="Sample English (`EN`) exclusively instead of the 80/20 15-language SYNTH prior.",
    )
    p_gen.add_argument("--verdict-tau", type=float, default=0.50)
    p_gen.add_argument("--num-plans", type=int, default=3)
    p_gen.add_argument("--dpp-keep", type=int, default=1)
    p_gen.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p_gen.add_argument("--max-model-len", type=int, default=4096)
    p_gen.add_argument("--max-num-seqs", type=int, default=64)
    p_gen.add_argument("--max-loras", type=int, default=2)
    p_gen.add_argument("--enforce-eager", action="store_true")
    p_gen.add_argument("--cache-dir", type=Path, default=None)
    p_gen.add_argument(
        "--push-to-hub",
        default=None,
        metavar="REPO_ID",
        help="Upload generated Parquet shard + Dataset Card directly to Hugging Face (`user/dataset`).",
    )
    p_gen.add_argument("--private", action="store_true", help="Create private Hub dataset repo.")

    # 3. `flintstone publish`
    p_pub = sub.add_parser(
        "publish",
        help="Upload an existing FlintStone output directory to Hugging Face Hub as a dataset.",
    )
    p_pub.add_argument("--out-dir", type=Path, required=True)
    p_pub.add_argument("--repo-id", required=True, help="Destination HF dataset repo (`user/name`).")
    p_pub.add_argument("--private", action="store_true")
    p_pub.add_argument(
        "--commit-message",
        default="Upload FlintStone synthetic pre-training corpus",
    )

    # 4. `flintstone serve`
    p_srv = sub.add_parser(
        "serve",
        help="Download all 5 FlintStone LoRAs from HF and launch `vllm serve Qwen/Qwen3.5-4B`.",
    )
    p_srv.add_argument("--host", default="0.0.0.0")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p_srv.add_argument("--max-model-len", type=int, default=8192)
    p_srv.add_argument("--cache-dir", type=Path, default=None)
    p_srv.add_argument("--dry-run", action="store_true", help="Print the vllm serve command and exit.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "download":
        paths = ensure_adapters_downloaded(cache_dir=args.cache_dir, revision=args.revision)
        payload = {
            role: {"repo_id": FLINTSTONE_ADAPTER_REPOS[role], "local_snapshot": str(p)}
            for role, p in paths.items()
        }
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "generate":
        from flintstone.engine import FlintStoneConfig, run_generation_pipeline

        cfg = FlintStoneConfig(
            mode=args.mode,
            num_records=args.num_records,
            seed=args.seed,
            english_only=args.english_only,
            verdict_tau=args.verdict_tau,
            num_plans=args.num_plans,
            dpp_keep=args.dpp_keep,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            max_loras=args.max_loras,
            enforce_eager=args.enforce_eager,
            cache_dir=args.cache_dir,
            seeds_path=args.seeds,
        )
        result = run_generation_pipeline(
            cfg,
            out_dir=args.out_dir,
            push_to_hub=args.push_to_hub,
            private=args.private,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    if args.command == "publish":
        url = publish_dataset_to_hub(
            args.out_dir,
            args.repo_id,
            private=args.private,
            commit_message=args.commit_message,
        )
        print(json.dumps({"repo_id": args.repo_id, "url": url}, indent=2))
        return 0

    if args.command == "serve":
        paths = ensure_adapters_downloaded(cache_dir=args.cache_dir)
        vllm_bin = shutil.which("vllm") or str(Path(sys.executable).parent / "vllm")
        lora_Specs = [f"flintstone_{role}={path}" for role, path in paths.items()]
        cmd = [
            vllm_bin,
            "serve",
            BASE_MODEL_ID,
            "--host",
            args.host,
            "--port",
            str(args.port),
            "--dtype",
            "bfloat16",
            "--language-model-only",
            "--max-model-len",
            str(args.max_model_len),
            "--gpu-memory-utilization",
            str(args.gpu_memory_utilization),
            "--enable-prefix-caching",
            "--max-logprobs",
            "32",
            "--enable-lora",
            "--max-lora-rank",
            "64",
            "--max-loras",
            "5",
            "--lora-modules",
            *lora_Specs,
        ]
        if args.dry_run:
            print(" ".join(cmd))
            return 0
        os.execvp(cmd[0], cmd)

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
