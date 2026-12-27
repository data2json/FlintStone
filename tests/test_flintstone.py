"""CPU unit tests for FlintStone stenography, entropy calibration, prompts, Parquet writer, and CLI."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pyarrow.parquet as pq

from flintstone.cli import build_parser
from flintstone.hub import FLINTSTONE_ADAPTER_REPOS, write_dataset_bundle
from flintstone.prompts import (
    SYNTH_TASKS,
    Constraints,
    load_seed_records,
    render_grounded_answer_prompt,
    render_grounded_instruct_prompt,
    render_guided_reasoning_prompt,
    render_pretrain_document,
    render_query_prompt,
    render_standalone_instruct_prompt,
    render_synth_task_prompt,
    render_verdict_prompt,
)
from flintstone.steno import (
    audit_steno_trace,
    calibrate_trace_entropy,
    check_blueprint_guard,
    has_container_phrase,
    is_clean_standalone_query,
    parse_grounding_and_instruction,
    parse_open_string,
    platt_prob,
    select_dpp_subset,
    split_think_and_body,
    token_shannon_entropy_from_logprobs,
)


def test_canonical_hf_repos() -> None:
    assert set(FLINTSTONE_ADAPTER_REPOS.keys()) == {
        "query",
        "instruct",
        "reasoning",
        "answer",
        "verdict",
    }
    for repo_id in FLINTSTONE_ADAPTER_REPOS.values():
        assert repo_id.startswith("essobi/FlintStone-4B-")


def test_open_string_and_blueprint_parsers_preserve_latex() -> None:
    s = parse_open_string(r'Compute \eta = 1 - \frac{T_C}{T_H} and \theta."}')
    assert s == r"Compute \eta = 1 - \frac{T_C}{T_H} and \theta."

    mode, bp = parse_grounding_and_instruction(
        r'negative", "self_instruction": "State upfront in first person that exact steam pressure in Pascals is unrecorded, then give \eta = 1 - T_C/T_H concisely."}'
    )
    assert mode == "negative"
    assert bp is not None and r"\eta" in bp
    assert check_blueprint_guard(bp)


def test_container_and_spoiler_guards() -> None:
    assert has_container_phrase("According to the provided text, efficiency is bounded.")
    assert has_container_phrase("Selon le texte fourni, la valeur manque.")
    assert not has_container_phrase(
        "I do not have the exact steam pressure for Carnot's 1824 cylinder."
    )
    assert not check_blueprint_guard(
        "Mention from the passage that 12 + 30 = 42 and output \\boxed{42}."
    )
    assert is_clean_standalone_query(
        "Why does Carnot thermal efficiency depend only on reservoir temperatures?"
    )
    assert not is_clean_standalone_query("According to the passage, what did Carnot prove?")


def test_steno_audit_and_entropy_calibration() -> None:
    raw = (
        "├─ Parse Carnot bounds → T_H=900 K, T_C=300 K ⟨H≈0.0⟩\n"
        "├─ ● Reversible limit η = 1 - 300/900 = 2/3\n"
        "└─ □ Verify unit conversion → ⊡ 0 container leaks ✓\n"
        "∴ Output work W = 2.7 MJ.\n"
        "</think>\n\n"
        "The engine delivers 2.7 MJ of mechanical work per cycle."
    )
    # Build synthetic char spans & nontrivial token entropies
    words = raw.split(" ")
    spans: list[tuple[int, int]] = []
    ents: list[float] = []
    cursor = 0
    for idx, w in enumerate(words):
        end = cursor + len(w) + 1
        spans.append((cursor, end))
        cursor = end
        ents.append(0.62 if idx % 4 == 0 else 0.18)

    calibrated, stats = calibrate_trace_entropy(raw, spans, ents, prefilled_think=True, min_tags=2)
    split = split_think_and_body(calibrated, prefilled_think=True)
    assert split is not None
    trace, body = split
    audit = audit_steno_trace(trace, query_result="positive", require_entropy=True)
    assert audit.hard_steno_ok
    assert audit.steno_score >= 0.95
    assert len(audit.entropy_values) >= 2
    assert stats["n_calibrated_tags"] >= 2.0
    assert "2.7 MJ" in body


def test_shannon_entropy_and_platt_calibration() -> None:
    uniform_two = {"a": math.log(0.5), "b": math.log(0.5)}
    h = token_shannon_entropy_from_logprobs(uniform_two)
    assert abs(h - math.log(2.0)) < 1e-6
    assert platt_prob(2.5) > 0.95
    assert platt_prob(-4.0) < 0.05


def test_dpp_selects_diverse_modes_and_plans() -> None:
    cands = [
        ("positive", "Derive Carnot thermal efficiency from reservoir temperatures directly.", 1.0),
        ("positive", "Derive Carnot thermal efficiency from reservoir temperatures plainly.", 0.99),
        ("negative", "State in first person that prototype cylinder pressure is unrecorded.", 0.95),
    ]
    picked = select_dpp_subset(cands, k=2)
    assert len(picked) == 2
    assert 0 in picked and 2 in picked


def test_builtin_seeds_and_prompt_builders() -> None:
    seeds = load_seed_records()
    assert len(seeds) >= 20
    rng = random.Random(42)
    c = Constraints.sample(rng, english_only=True, query_result="negative")
    s0, s1 = seeds[0], seeds[1]
    assert "<TEXT>" in render_query_prompt(s0["title"], s0["passage"], c)
    assert "grounding_mode" in render_grounded_instruct_prompt(
        s0["title"], s0["passage"], "What pressure was used?", c
    )
    assert "grounding_mode" in render_standalone_instruct_prompt(s0["frontier_query"])
    assert "self_instruction" in render_grounded_answer_prompt(
        s0["title"], s0["passage"], "Q?", "State missing metric.", c
    )
    assert "Verdict:" in render_verdict_prompt(s0["title"], s0["passage"], "Q?", "A.")
    assert "<think>" in render_guided_reasoning_prompt("Q?", "Plan step by step.")
    for task in SYNTH_TASKS:
        p = render_synth_task_prompt(task, s0, [s1], c, query="Test query?")
        assert p.endswith("<think>\n")


def test_write_dataset_bundle_and_cli_parser(tmp_path: Path) -> None:
    rec = {
        "id": "flintstone-000000",
        "pipeline": "standalone_qia",
        "task_or_domain": "frontier:gpu_kernels",
        "grounding_mode": "positive",
        "target_language": "EN",
        "complexity": "complex",
        "user_profile": "expert",
        "seed_title": "",
        "seed_passage": "",
        "query": "Why pad float tile[32][32] to [32][33]?",
        "self_instruction": "Show bank index modulo 32 for stride-32 vs stride-33.",
        "steno_think": "├─ ● Bank = (32*t + c) mod 32 = c ⟨H≈0.1⟩\n∴ +1 padding makes stride 33 coprime to 32 ✓",
        "answer": "Padding shifts each row by one bank so all 32 warp threads hit distinct banks.",
        "pretrain_text": render_pretrain_document(
            query="Why pad float tile[32][32] to [32][33]?",
            steno_think="├─ ● Bank = (32*t + c) mod 32 = c ⟨H≈0.1⟩\n∴ +1 padding ✓",
            answer="Padding shifts each row by one bank.",
        ),
        "verdict_p_hard_ok": None,
        "steno_score": 0.85,
        "mean_token_entropy_nats": 0.14,
        "n_entropy_tags": 1,
        "container_free": True,
    }
    report = {
        "num_records": 1,
        "container_free_rate": 1.0,
        "mean_steno_score": 0.85,
        "mean_token_entropy_nats": 0.14,
        "mean_verdict_p_hard_ok": 0.0,
        "elapsed_seconds": 1.2,
    }
    paths = write_dataset_bundle([rec], report, tmp_path, repo_id="essobi/FlintStone-Sample-Corpus")
    table = pq.read_table(paths["parquet"])
    assert table.num_rows == 1
    card = paths["readme"].read_text(encoding="utf-8")
    assert "license: cc-by-4.0" in card
    assert "essobi/FlintStone-Sample-Corpus" in card
    assert json.loads(paths["report"].read_text(encoding="utf-8"))["num_records"] == 1

    parser = build_parser()
    parsed = parser.parse_args(
        [
            "generate",
            "--mode",
            "all",
            "--num-records",
            "48",
            "--out-dir",
            str(tmp_path),
            "--push-to-hub",
            "essobi/FlintStone-Sample-Corpus",
        ]
    )
    assert parsed.command == "generate"
    assert parsed.num_records == 48
    assert parsed.push_to_hub == "essobi/FlintStone-Sample-Corpus"
