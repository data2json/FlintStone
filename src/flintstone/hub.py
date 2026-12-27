"""Hugging Face Hub integration: pull the 5 FlintStone LoRAs & publish generated datasets."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, snapshot_download

BASE_MODEL_ID = "Qwen/Qwen3.5-4B"

FLINTSTONE_ADAPTER_REPOS: dict[str, str] = {
    "query": "essobi/FlintStone-4B-Query",
    "instruct": "essobi/FlintStone-4B-Instruct",
    "reasoning": "essobi/FlintStone-4B-Reasoning",
    "answer": "essobi/FlintStone-4B-Answer",
    "verdict": "essobi/FlintStone-4B-Verdict",
}

FLINTSTONE_LORA_IDS: dict[str, int] = {
    "query": 1,
    "instruct": 2,
    "reasoning": 3,
    "answer": 4,
    "verdict": 5,
}

PARQUET_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("pipeline", pa.string()),
        ("task_or_domain", pa.string()),
        ("grounding_mode", pa.string()),
        ("target_language", pa.string()),
        ("complexity", pa.string()),
        ("user_profile", pa.string()),
        ("seed_title", pa.string()),
        ("seed_passage", pa.string()),
        ("query", pa.string()),
        ("self_instruction", pa.string()),
        ("steno_think", pa.string()),
        ("answer", pa.string()),
        ("pretrain_text", pa.string()),
        ("verdict_p_hard_ok", pa.float64()),
        ("steno_score", pa.float64()),
        ("mean_token_entropy_nats", pa.float64()),
        ("n_entropy_tags", pa.int32()),
        ("container_free", pa.bool_()),
    ]
)


@dataclass(frozen=True)
class PlattCalibration:
    temperature: float = 0.61659
    bias: float = 1.45392
    cue: str = "\n\nIs the answer above correct? Answer Yes or No.\nVerdict:"
    yes_token: str = " Yes"
    no_token: str = " No"
    default_threshold: float = 0.50


def ensure_adapters_downloaded(
    *,
    roles: Sequence[str] | None = None,
    repo_overrides: Mapping[str, str] | None = None,
    cache_dir: str | Path | None = None,
    revision: str = "main",
    token: str | None = None,
) -> dict[str, Path]:
    """Download the requested FlintStone-4B LoRA snapshots from Hugging Face Hub."""
    wanted = list(roles) if roles is not None else list(FLINTSTONE_ADAPTER_REPOS.keys())
    overrides = dict(repo_overrides or {})
    resolved: dict[str, Path] = {}
    cache_str = str(cache_dir) if cache_dir is not None else None
    for role in wanted:
        if role not in FLINTSTONE_ADAPTER_REPOS:
            raise KeyError(f"Unknown FlintStone adapter role: {role!r}")
        repo_id = overrides.get(role, FLINTSTONE_ADAPTER_REPOS[role])
        local_candidate = Path(repo_id)
        if local_candidate.is_dir() and (local_candidate / "adapter_config.json").is_file():
            resolved[role] = local_candidate.resolve()
            continue
        snap = snapshot_download(
            repo_id=repo_id,
            repo_type="model",
            revision=revision,
            cache_dir=cache_str,
            token=token,
            allow_patterns=[
                "adapter_config.json",
                "adapter_model.safetensors",
                "platt_calibration.json",
                "README.md",
            ],
        )
        resolved[role] = Path(snap).resolve()
    return resolved


def load_platt_calibration(verdict_dir: Path) -> PlattCalibration:
    """Load `platt_calibration.json` shipped inside `essobi/FlintStone-4B-Verdict`."""
    cfg_path = verdict_dir / "platt_calibration.json"
    if not cfg_path.is_file():
        return PlattCalibration()
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    return PlattCalibration(
        temperature=float(raw.get("temperature", 0.61659)),
        bias=float(raw.get("bias", 1.45392)),
        cue=str(raw.get("cue", "\n\nIs the answer above correct? Answer Yes or No.\nVerdict:")),
        yes_token=str(raw.get("yes_token", " Yes")),
        no_token=str(raw.get("no_token", " No")),
        default_threshold=float(raw.get("default_threshold", 0.50)),
    )


def render_dataset_card(
    records: Sequence[Mapping[str, Any]],
    report: Mapping[str, Any],
    *,
    repo_id: str | None = None,
) -> str:
    """Render an auto-configured Hugging Face Dataset Card (`README.md`) for generated corpora."""
    n = len(records)
    by_pipe = Counter(str(r.get("pipeline", "unknown")) for r in records)
    by_mode = Counter(str(r.get("grounding_mode", "positive")) for r in records)
    by_lang = Counter(str(r.get("target_language", "EN")).lower() for r in records)
    langs_yaml = "\n".join(f"- {lc}" for lc in sorted(by_lang.keys()) if len(lc) == 2) or "- en"
    title = repo_id.split("/")[-1] if repo_id else "FlintStone Synthetic Pre-Training Corpus"
    load_target = repo_id or "<your-username>/<your-flintstone-dataset>"

    size_cat = (
        "n<1K"
        if n < 1_000
        else ("1K<n<10K" if n < 10_000 else ("10K<n<100K" if n < 100_000 else "100K<n<1M"))
    )

    pipe_rows = "\n".join(
        f"| `{p}` | `{cnt}` | `{100.0 * cnt / max(1, n):.1f}%` |"
        for p, cnt in sorted(by_pipe.items())
    )
    mode_rows = "\n".join(
        f"| `{m}` | `{cnt}` | `{100.0 * cnt / max(1, n):.1f}%` |"
        for m, cnt in sorted(by_mode.items())
    )

    container_free_rate = float(report.get("container_free_rate", 1.0)) * 100.0
    mean_steno = float(report.get("mean_steno_score", 0.0))
    mean_verdict = float(report.get("mean_verdict_p_hard_ok", 0.0))
    mean_ent = float(report.get("mean_token_entropy_nats", 0.0))
    wall_s = float(report.get("elapsed_seconds", 0.0))

    return f"""---
license: cc-by-4.0
task_categories:
- text-generation
- question-answering
language:
{langs_yaml}
size_categories:
- {size_cat}
tags:
- flintstone
- synth
- synthetic-data
- pretraining
- stenographic-reasoning
- rlvr
- qwen3.5
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*.parquet
---

# {title}

Synthetic pre-training corpus generated end-to-end with **[FlintStone](https://github.com/data2json/FlintStone)**—an open-source (`Apache-2.0`) reproduction and `Q -> I -> A` RLVR extension of [PleiAs](https://huggingface.co/PleIAs)'s [***It's All Training*** (`arXiv:2609.37891`)](https://arxiv.org/abs/2609.37891) ([**SYNTH**](https://huggingface.co/datasets/PleIAs/SYNTH) / [**BAGUETTOTRON**](https://huggingface.co/PleIAs/Baguettotron), NeurIPS 2026)—using the 5 co-resident `Qwen/Qwen3.5-4B` LoRA adapters on Hugging Face Hub:

1. [`essobi/FlintStone-4B-Query`](https://huggingface.co/essobi/FlintStone-4B-Query) — Stage-0 6-axis SYNTH constraint-prior query generator (`positive`/`negative`/`absurd`/`ambiguous`)
2. [`essobi/FlintStone-4B-Instruct`](https://huggingface.co/essobi/FlintStone-4B-Instruct) — Stage-1 RLVR-trained blind blueprint planner (`Q -> I` & `(<TEXT>, Q) -> I`, `k-DPP` diverse plans)
3. [`essobi/FlintStone-4B-Reasoning`](https://huggingface.co/essobi/FlintStone-4B-Reasoning) — Stage-2A stenographic `<think>` (`├─/└─`, `→/↺/∴`, `●/◐/○/⚠`, `□/⊡/✓`) + live `vLLM` `logprobs=20` Shannon entropy `⟨H≈X.X⟩` solver
4. [`essobi/FlintStone-4B-Answer`](https://huggingface.co/essobi/FlintStone-4B-Answer) — Stage-2B container-free multilingual `<TEXT>`-grounded responder
5. [`essobi/FlintStone-4B-Verdict`](https://huggingface.co/essobi/FlintStone-4B-Verdict) — Stage-3 1-token Platt-calibrated `Yes`/`No` quality & grounding filter

## Corpus Summary & Telemetry

- **Verified Records:** `{n}`
- **Container-Phrase-Free Rate:** `{container_free_rate:.2f}%`
- **Mean Stenographic Audit Score (steno tracks):** `{mean_steno:.4f}`
- **Mean Token Decision Entropy (`⟨H≈X.X⟩` trace tokens):** `{mean_ent:.4f} nats`
- **Mean Grounded `FlintStone-4B-Verdict` `p_hard_ok`:** `{mean_verdict:.4f}`
- **Generation Wall-Clock:** `{wall_s:.1f} s`

### Pipeline Distribution

| Pipeline Track | Records | Share |
|---|---:|---:|
{pipe_rows}

### Epistemic Grounding Mode Distribution

| Grounding Mode | Records | Share |
|---|---:|---:|
{mode_rows}

## Loading from Hugging Face

```python
from datasets import load_dataset

ds = load_dataset("{load_target}", split="train")
print(ds[0]["pretrain_text"])
```

## Reproducing or Scaling Generation

```bash
pip install "git+https://github.com/data2json/FlintStone.git"

flintstone generate \\
  --mode all \\
  --num-records {max(n, 48)} \\
  --out-dir ./flintstone_corpus \\
  --push-to-hub {load_target}
```
"""


def write_dataset_bundle(
    records: Sequence[Mapping[str, Any]],
    report: Mapping[str, Any],
    out_dir: str | Path,
    *,
    repo_id: str | None = None,
) -> dict[str, Path]:
    """Write Parquet shard, JSONL mirror, telemetry report, and HF Dataset Card to `out_dir`."""
    root = Path(out_dir).resolve()
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    normalized: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        normalized.append(
            {
                "id": str(rec.get("id") or f"flintstone-{idx:06d}"),
                "pipeline": str(rec.get("pipeline") or ""),
                "task_or_domain": str(rec.get("task_or_domain") or ""),
                "grounding_mode": str(rec.get("grounding_mode") or "positive"),
                "target_language": str(rec.get("target_language") or "EN"),
                "complexity": str(rec.get("complexity") or "moderate"),
                "user_profile": str(rec.get("user_profile") or "expert"),
                "seed_title": str(rec.get("seed_title") or ""),
                "seed_passage": str(rec.get("seed_passage") or ""),
                "query": str(rec.get("query") or ""),
                "self_instruction": str(rec.get("self_instruction") or ""),
                "steno_think": str(rec.get("steno_think") or ""),
                "answer": str(rec.get("answer") or ""),
                "pretrain_text": str(rec.get("pretrain_text") or ""),
                "verdict_p_hard_ok": (
                    float(rec["verdict_p_hard_ok"])
                    if rec.get("verdict_p_hard_ok") is not None
                    else float("nan")
                ),
                "steno_score": float(rec.get("steno_score") or 0.0),
                "mean_token_entropy_nats": float(rec.get("mean_token_entropy_nats") or 0.0),
                "n_entropy_tags": int(rec.get("n_entropy_tags") or 0),
                "container_free": bool(rec.get("container_free", True)),
            }
        )

    parquet_path = data_dir / "train-00000-of-00001.parquet"
    table = pa.Table.from_pylist(normalized, schema=PARQUET_SCHEMA)
    pq.write_table(table, parquet_path, compression="zstd")

    jsonl_path = root / "corpus.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for row in normalized:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    report_path = root / "generation_report.json"
    report_path.write_text(json.dumps(dict(report), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    readme_path = root / "README.md"
    readme_path.write_text(
        render_dataset_card(normalized, report, repo_id=repo_id),
        encoding="utf-8",
    )

    return {
        "parquet": parquet_path,
        "jsonl": jsonl_path,
        "report": report_path,
        "readme": readme_path,
    }


def publish_dataset_to_hub(
    out_dir: str | Path,
    repo_id: str,
    *,
    private: bool = False,
    token: str | None = None,
    commit_message: str = "Upload FlintStone synthetic pre-training corpus",
) -> str:
    """Create (or update) a Hugging Face dataset repository from a written FlintStone bundle."""
    root = Path(out_dir).resolve()
    parquet_path = root / "data" / "train-00000-of-00001.parquet"
    report_path = root / "generation_report.json"
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Missing Parquet shard at {parquet_path}")

    # Re-render README with the destination `repo_id` so the load_dataset snippet matches.
    records = pq.read_table(parquet_path).to_pylist()
    report = (
        json.loads(report_path.read_text(encoding="utf-8"))
        if report_path.is_file()
        else {"num_records": len(records)}
    )
    (root / "README.md").write_text(
        render_dataset_card(records, report, repo_id=repo_id),
        encoding="utf-8",
    )

    api = HfApi(token=token)
    api.create_repo(
        repo_id=repo_id,
        repo_type="dataset",
        private=private,
        exist_ok=True,
    )
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(root),
        commit_message=commit_message,
        allow_patterns=[
            "README.md",
            "generation_report.json",
            "corpus.jsonl",
            "data/*.parquet",
        ],
    )
    return f"https://huggingface.co/datasets/{repo_id}"
