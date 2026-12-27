"""Single-engine multi-LoRA vLLM corpus synthesizer for FlintStone."""

from __future__ import annotations

import math
import random
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from flintstone.hub import (
    BASE_MODEL_ID,
    FLINTSTONE_ADAPTER_REPOS,
    FLINTSTONE_LORA_IDS,
    PlattCalibration,
    ensure_adapters_downloaded,
    load_platt_calibration,
    publish_dataset_to_hub,
    write_dataset_bundle,
)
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
    extract_vllm_token_spans_and_entropies,
    has_container_phrase,
    is_clean_standalone_query,
    parse_grounding_and_instruction,
    parse_open_string,
    platt_prob,
    select_dpp_subset,
    split_think_and_body,
)

PIPELINE_MODES: tuple[str, ...] = ("synth_steno", "grounded_qia", "standalone_qia", "all")


@dataclass
class FlintStoneConfig:
    mode: str = "all"
    num_records: int = 48
    seed: int = 20261227
    english_only: bool = False
    verdict_tau: float = 0.50
    num_plans: int = 3
    dpp_keep: int = 1
    gpu_memory_utilization: float = 0.85
    max_model_len: int = 4096
    max_num_seqs: int = 64
    max_loras: int = 2
    max_cpu_loras: int = 8
    enforce_eager: bool = False
    cache_dir: str | Path | None = None
    seeds_path: str | Path | None = None
    repo_overrides: dict[str, str] = field(default_factory=dict)


def _roles_for_mode(mode: str) -> list[str]:
    if mode == "synth_steno":
        return ["query", "reasoning"]
    if mode == "grounded_qia":
        return ["query", "instruct", "answer", "verdict"]
    if mode == "standalone_qia":
        return ["instruct", "reasoning"]
    return ["query", "instruct", "reasoning", "answer", "verdict"]


def _extract_token_logprob(lp_dict: Mapping[Any, Any] | None, target_piece: str, tok: Any) -> float:
    """Find logprob of `target_piece` (`" Yes"` or `" No"`) inside one vLLM logprob dictionary."""
    if not lp_dict:
        return -20.0
    cand_ids = tok.encode(target_piece, add_special_tokens=False)
    if cand_ids and cand_ids[0] in lp_dict:
        entry = lp_dict[cand_ids[0]]
        return float(getattr(entry, "logprob", entry))
    for val in lp_dict.values():
        dec = getattr(val, "decoded_token", None)
        if dec == target_piece:
            return float(getattr(val, "logprob", val))
    return -20.0


class FlintStoneEngine:
    """Co-hosts all required `essobi/FlintStone-4B-*` LoRAs inside a single vLLM engine."""

    def __init__(self, cfg: FlintStoneConfig) -> None:
        if cfg.mode not in PIPELINE_MODES:
            raise ValueError(f"Unsupported mode {cfg.mode!r}; choose from {PIPELINE_MODES}")
        self.cfg = cfg
        roles = _roles_for_mode(cfg.mode)
        self.adapter_paths = ensure_adapters_downloaded(
            roles=roles,
            repo_overrides=cfg.repo_overrides,
            cache_dir=cfg.cache_dir,
        )
        self.platt = (
            load_platt_calibration(self.adapter_paths["verdict"])
            if "verdict" in self.adapter_paths
            else PlattCalibration()
        )

        import torch
        from transformers import AutoTokenizer
        from vllm import LLM
        from vllm.lora.request import LoRARequest

        gpu_mem = cfg.gpu_memory_utilization
        max_seqs = cfg.max_num_seqs
        eager = cfg.enforce_eager
        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            free_frac = free_b / max(total_b, 1)
            free_gib = free_b / (1024**3)
            # Gracefully adapt when co-located with another workload on a shared 24 GB GPU
            if gpu_mem > free_frac * 0.90:
                gpu_mem = round(max(0.35, free_frac * 0.88), 3)
            if free_gib < 16.0:
                max_seqs = min(max_seqs, 24)
                eager = True

        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
        self.llm = LLM(
            model=BASE_MODEL_ID,
            dtype="bfloat16",
            language_model_only=True,
            enable_lora=True,
            max_loras=cfg.max_loras,
            max_cpu_loras=max(cfg.max_cpu_loras, cfg.max_loras, 5),
            max_lora_rank=64,
            max_logprobs=32,
            max_model_len=cfg.max_model_len,
            gpu_memory_utilization=gpu_mem,
            max_num_seqs=max_seqs,
            enforce_eager=eager,
            enable_prefix_caching=True,
        )
        self.loras: dict[str, Any] = {
            role: LoRARequest(
                lora_name=f"flintstone_{role}",
                lora_int_id=FLINTSTONE_LORA_IDS[role],
                lora_path=str(path),
            )
            for role, path in self.adapter_paths.items()
        }

    def _synthesize_queries_batch(
        self,
        items: Sequence[tuple[Mapping[str, Any], Constraints]],
    ) -> list[str]:
        from vllm import SamplingParams

        prompts = [render_query_prompt(s["title"], s["passage"], c) for s, c in items]
        sp = SamplingParams(
            temperature=0.65,
            top_p=0.90,
            top_k=20,
            max_tokens=160,
        )
        outs = self.llm.generate(prompts, sp, lora_request=self.loras["query"])
        queries: list[str] = []
        for (seed, _c), req_out in zip(items, outs):
            parsed = parse_open_string(req_out.outputs[0].text)
            if parsed and is_clean_standalone_query(parsed):
                queries.append(parsed)
            else:
                # Fallback to seed's standalone frontier_query so batch slots stay productive
                queries.append(
                    str(
                        seed.get("frontier_query")
                        or f"Explain the core mechanism and quantitative invariants of {seed['title']}."
                    )
                )
        return queries

    def run_synth_steno(self, target_count: int, seeds: Sequence[Mapping[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
        """Track 1: 7-task PleiAs SYNTH stenographic `<think>` + live `logprobs=20` `⟨H≈X.X⟩` synthesis."""
        from vllm import SamplingParams

        oversample = max(target_count + 4, math.ceil(target_count * 1.30))
        specs: list[tuple[str, Mapping[str, Any], list[Mapping[str, Any]], Constraints]] = []
        for idx in range(oversample):
            task = SYNTH_TASKS[idx % len(SYNTH_TASKS)]
            seed = seeds[idx % len(seeds)]
            neighbors = [s for s in seeds if s["id"] != seed["id"]]
            rng.shuffle(neighbors)
            qr_override = "positive" if task in ("mcq", "arithmetic", "editing", "creative_writing") else None
            c = Constraints.sample(
                rng,
                english_only=self.cfg.english_only or (task == "arithmetic"),
                query_result=qr_override,
            )
            specs.append((task, seed, neighbors[:3], c))

        need_q_indices = [
            i for i, (task, _s, _n, _c) in enumerate(specs) if task in ("memorization", "rag", "conversation")
        ]
        queries_by_idx: dict[int, str] = {}
        if need_q_indices:
            q_batch = [(specs[i][1], specs[i][3]) for i in need_q_indices]
            minted = self._synthesize_queries_batch(q_batch)
            for i, q in zip(need_q_indices, minted):
                queries_by_idx[i] = q

        steno_prompts: list[str] = []
        user_queries: list[str] = []
        for i, (task, seed, nbrs, c) in enumerate(specs):
            q = queries_by_idx.get(i, "")
            if task == "arithmetic":
                q = str(seed.get("arithmetic_problem") or seed.get("frontier_query") or "")
            elif task == "mcq":
                q = f"Design a 5-option multiple-choice question on {seed['title']}."
            elif task == "editing":
                q = f"Synthesize a concise technical summary of:\n\n{seed['passage']}"
            elif task == "creative_writing":
                q = f"Write a 3-sentence scientific micro-essay explaining {seed['title']}."
            user_queries.append(q)
            steno_prompts.append(render_synth_task_prompt(task, seed, nbrs, c, query=q) + "├─ ")

        sp_reason = SamplingParams(
            temperature=0.35,
            top_p=0.95,
            top_k=20,
            max_tokens=700,
            logprobs=20,
            stop=["<|im_end|>"],
        )
        outs = self.llm.generate(steno_prompts, sp_reason, lora_request=self.loras["reasoning"])

        records: list[dict[str, Any]] = []
        for (task, seed, _nbrs, c), uq, req_out in zip(specs, user_queries, outs):
            comp = req_out.outputs[0]
            raw = "├─ " + comp.text
            spans, ents = extract_vllm_token_spans_and_entropies(comp, self.tokenizer)
            spans = [(0, 3)] + [(s + 3, e + 3) for s, e in spans]
            ents = [0.0] + ents
            calibrated, estats = calibrate_trace_entropy(
                raw, spans, ents, prefilled_think=True, min_tags=2
            )
            split = split_think_and_body(calibrated, prefilled_think=True)
            if split is None:
                continue
            trace, body = split
            c_free = not has_container_phrase(body)
            if not c_free and task != "editing":
                continue
            audit = audit_steno_trace(trace, query_result=c.query_result, require_entropy=True)
            if not audit.valid_structure or audit.steno_score < 0.65:
                continue
            records.append(
                {
                    "pipeline": "synth_steno",
                    "task_or_domain": f"synth:{task}",
                    "grounding_mode": c.query_result,
                    "target_language": c.target_language,
                    "complexity": c.complexity,
                    "user_profile": c.user_profile,
                    "seed_title": str(seed["title"]),
                    "seed_passage": str(seed["passage"]),
                    "query": uq,
                    "self_instruction": "",
                    "steno_think": trace,
                    "answer": body,
                    "pretrain_text": render_pretrain_document(
                        query=uq, steno_think=trace, answer=body
                    ),
                    "verdict_p_hard_ok": None,
                    "steno_score": audit.steno_score,
                    "mean_token_entropy_nats": float(estats.get("mean_token_H", 0.0)),
                    "n_entropy_tags": len(audit.entropy_values),
                    "container_free": c_free,
                }
            )
            if len(records) >= target_count:
                break
        return records

    def run_grounded_qia(self, target_count: int, seeds: Sequence[Mapping[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
        """Track 2: 4-Stage Blind Grounded `<TEXT>` Pipeline (`Query -> Instruct [k-DPP] -> Answer -> Verdict`)."""
        from vllm import SamplingParams

        oversample = max(target_count + 6, math.ceil(target_count * 1.40))
        items: list[tuple[Mapping[str, Any], Constraints]] = []
        # Guarantee balanced representation across all 4 grounding modes (`positive`, `negative`, `absurd`, `ambiguous`)
        forced_modes = ("positive", "positive", "positive", "negative", "absurd", "ambiguous")
        for idx in range(oversample):
            seed = seeds[idx % len(seeds)]
            qr = forced_modes[idx % len(forced_modes)] if idx < len(forced_modes) * 2 else None
            c = Constraints.sample(rng, english_only=self.cfg.english_only, query_result=qr)
            items.append((seed, c))

        queries = self._synthesize_queries_batch(items)

        ins_prompts = [
            render_grounded_instruct_prompt(seed["title"], seed["passage"], q, c)
            for (seed, c), q in zip(items, queries)
        ]
        n_plans = max(1, self.cfg.num_plans)
        sp_ins = SamplingParams(
            n=n_plans,
            temperature=0.70 if n_plans > 1 else 0.0,
            top_p=0.80 if n_plans > 1 else 1.0,
            top_k=20 if n_plans > 1 else -1,
            presence_penalty=1.5 if n_plans > 1 else 0.0,
            max_tokens=200,
            stop=["\n", "<|im_end|>"],
        )
        ins_outs = self.llm.generate(ins_prompts, sp_ins, lora_request=self.loras["instruct"])

        ans_jobs: list[tuple[int, str, str]] = []
        ans_prompts: list[str] = []
        for item_idx, ((seed, c), q, req_out) in enumerate(zip(items, queries, ins_outs)):
            parsed_plans: list[tuple[str, str]] = []
            dpp_cands: list[tuple[str | None, str | None, float]] = []
            for ch in req_out.outputs:
                mode_pred, bp = parse_grounding_and_instruction(ch.text)
                if not bp:
                    continue
                clean_bp = check_blueprint_guard(bp)
                qual = 1.0 if clean_bp else (0.35 if not has_container_phrase(bp) else 0.05)
                parsed_plans.append((mode_pred or c.query_result, bp))
                dpp_cands.append((mode_pred, bp, qual))
            if not parsed_plans:
                continue
            keep = min(max(1, self.cfg.dpp_keep), len(parsed_plans))
            for pick_i in select_dpp_subset(dpp_cands, keep):
                pmode, bp = parsed_plans[pick_i]
                ans_jobs.append((item_idx, pmode, bp))
                ans_prompts.append(
                    render_grounded_answer_prompt(seed["title"], seed["passage"], q, bp, c)
                )

        if not ans_prompts:
            return []

        sp_ans = SamplingParams(
            temperature=0.0,
            max_tokens=420,
        )
        ans_outs = self.llm.generate(ans_prompts, sp_ans, lora_request=self.loras["answer"])

        verdict_jobs: list[tuple[int, str, str, str]] = []
        verdict_prompts: list[str] = []
        for (item_idx, pmode, bp), req_out in zip(ans_jobs, ans_outs):
            ans = parse_open_string(req_out.outputs[0].text)
            if not ans or has_container_phrase(ans):
                continue
            seed, _c = items[item_idx]
            q = queries[item_idx]
            verdict_jobs.append((item_idx, pmode, bp, ans))
            verdict_prompts.append(
                render_verdict_prompt(
                    seed["title"],
                    seed["passage"],
                    q,
                    ans,
                    cue=self.platt.cue,
                )
            )

        if not verdict_prompts:
            return []

        sp_verdict = SamplingParams(
            temperature=0.0,
            max_tokens=1,
            logprobs=20,
        )
        v_outs = self.llm.generate(verdict_prompts, sp_verdict, lora_request=self.loras["verdict"])

        best_by_item: dict[int, dict[str, Any]] = {}
        for (item_idx, pmode, bp, ans), req_out in zip(verdict_jobs, v_outs):
            comp = req_out.outputs[0]
            first_lp = comp.logprobs[0] if comp.logprobs else None
            lp_yes = _extract_token_logprob(first_lp, self.platt.yes_token, self.tokenizer)
            lp_no = _extract_token_logprob(first_lp, self.platt.no_token, self.tokenizer)
            p_ok = platt_prob(
                lp_yes - lp_no,
                temperature=self.platt.temperature,
                bias=self.platt.bias,
            )
            if p_ok < self.cfg.verdict_tau:
                continue
            seed, c = items[item_idx]
            q = queries[item_idx]
            rec = {
                "pipeline": "grounded_qia",
                "task_or_domain": f"grounded:{seed.get('domain', 'general')}",
                "grounding_mode": pmode,
                "target_language": c.target_language,
                "complexity": c.complexity,
                "user_profile": c.user_profile,
                "seed_title": str(seed["title"]),
                "seed_passage": str(seed["passage"]),
                "query": q,
                "self_instruction": bp,
                "steno_think": "",
                "answer": ans,
                "pretrain_text": render_pretrain_document(query=q, answer=ans),
                "verdict_p_hard_ok": round(p_ok, 4),
                "steno_score": 0.0,
                "mean_token_entropy_nats": 0.0,
                "n_entropy_tags": 0,
                "container_free": not (has_container_phrase(ans) or has_container_phrase(bp)),
            }
            prev = best_by_item.get(item_idx)
            if prev is None or rec["verdict_p_hard_ok"] > prev["verdict_p_hard_ok"]:
                best_by_item[item_idx] = rec

        ranked = sorted(best_by_item.values(), key=lambda r: r["verdict_p_hard_ok"], reverse=True)
        return ranked[:target_count]

    def run_standalone_qia(self, target_count: int, seeds: Sequence[Mapping[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
        """Track 3: RLVR Standalone `Q -> I -> steno <think> + A` (`FlintStone-4B-Instruct -> Reasoning`)."""
        from vllm import SamplingParams

        oversample = max(target_count + 4, math.ceil(target_count * 1.25))
        pool: list[tuple[str, str]] = []
        for s in seeds:
            dom = str(s.get("domain", "frontier"))
            if s.get("frontier_query"):
                pool.append((dom, str(s["frontier_query"])))
            if s.get("arithmetic_problem"):
                pool.append((f"{dom}_math", str(s["arithmetic_problem"])))
        rng.shuffle(pool)
        chosen_qs = [pool[i % len(pool)] for i in range(oversample)]

        ins_prompts = [render_standalone_instruct_prompt(q) for _dom, q in chosen_qs]
        n_plans = max(1, self.cfg.num_plans)
        sp_ins = SamplingParams(
            n=n_plans,
            temperature=0.70 if n_plans > 1 else 0.0,
            top_p=0.80 if n_plans > 1 else 1.0,
            top_k=20 if n_plans > 1 else -1,
            presence_penalty=1.5 if n_plans > 1 else 0.0,
            max_tokens=200,
            stop=["\n", "<|im_end|>"],
        )
        ins_outs = self.llm.generate(ins_prompts, sp_ins, lora_request=self.loras["instruct"])

        selected_plans: list[tuple[str, str, str, str]] = []
        guided_prompts: list[str] = []
        for (dom, q), req_out in zip(chosen_qs, ins_outs):
            parsed: list[tuple[str, str]] = []
            dpp_cands: list[tuple[str | None, str | None, float]] = []
            for ch in req_out.outputs:
                pmode, bp = parse_grounding_and_instruction(ch.text)
                if not bp:
                    continue
                ok = check_blueprint_guard(bp)
                parsed.append((pmode or "positive", bp))
                dpp_cands.append((pmode, bp, 1.0 if ok else 0.25))
            if not parsed:
                continue
            pick = select_dpp_subset(dpp_cands, 1)[0]
            pmode, bp = parsed[pick]
            selected_plans.append((dom, q, pmode, bp))
            guided_prompts.append(render_guided_reasoning_prompt(q, bp) + "├─ ")

        if not guided_prompts:
            return []

        # Official `precise_coding` preset (T=0.6, top_p=0.95, top_k=20, presence_penalty=0.0)
        sp_solve = SamplingParams(
            temperature=0.60,
            top_p=0.95,
            top_k=20,
            presence_penalty=0.0,
            max_tokens=820,
            logprobs=20,
            stop=["<|im_end|>"],
        )
        solve_outs = self.llm.generate(guided_prompts, sp_solve, lora_request=self.loras["reasoning"])

        records: list[dict[str, Any]] = []
        for (dom, q, pmode, bp), req_out in zip(selected_plans, solve_outs):
            comp = req_out.outputs[0]
            raw = "├─ " + comp.text
            spans, ents = extract_vllm_token_spans_and_entropies(comp, self.tokenizer)
            spans = [(0, 3)] + [(s + 3, e + 3) for s, e in spans]
            ents = [0.0] + ents
            calibrated, estats = calibrate_trace_entropy(
                raw, spans, ents, prefilled_think=True, min_tags=2
            )
            split = split_think_and_body(calibrated, prefilled_think=True)
            if split is None:
                continue
            trace, body = split
            if has_container_phrase(body) or has_container_phrase(bp):
                continue
            audit = audit_steno_trace(trace, query_result=pmode, require_entropy=True)
            records.append(
                {
                    "pipeline": "standalone_qia",
                    "task_or_domain": f"frontier:{dom}",
                    "grounding_mode": pmode,
                    "target_language": "EN",
                    "complexity": "complex",
                    "user_profile": "expert",
                    "seed_title": "",
                    "seed_passage": "",
                    "query": q,
                    "self_instruction": bp,
                    "steno_think": trace,
                    "answer": body,
                    "pretrain_text": render_pretrain_document(
                        query=q, steno_think=trace, answer=body
                    ),
                    "verdict_p_hard_ok": None,
                    "steno_score": audit.steno_score,
                    "mean_token_entropy_nats": float(estats.get("mean_token_H", 0.0)),
                    "n_entropy_tags": len(audit.entropy_values),
                    "container_free": True,
                }
            )
            if len(records) >= target_count:
                break
        return records

    def generate_corpus(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Run configured pipeline(s) and return `(verified_records, telemetry_report)`."""
        t0 = time.time()
        rng = random.Random(self.cfg.seed)
        seeds = load_seed_records(self.cfg.seeds_path)

        total = max(1, self.cfg.num_records)
        records: list[dict[str, Any]] = []
        if self.cfg.mode == "synth_steno":
            records.extend(self.run_synth_steno(total, seeds, rng))
        elif self.cfg.mode == "grounded_qia":
            records.extend(self.run_grounded_qia(total, seeds, rng))
        elif self.cfg.mode == "standalone_qia":
            records.extend(self.run_standalone_qia(total, seeds, rng))
        else:
            n1 = total // 3
            n2 = total // 3
            n3 = total - n1 - n2
            records.extend(self.run_synth_steno(n1, seeds, rng))
            records.extend(self.run_grounded_qia(n2, seeds, rng))
            records.extend(self.run_standalone_qia(n3, seeds, rng))

        for idx, rec in enumerate(records):
            rec["id"] = f"flintstone-{idx:06d}"

        elapsed = round(time.time() - t0, 2)
        steno_rows = [r for r in records if r["steno_think"]]
        verdict_rows = [r for r in records if r["verdict_p_hard_ok"] is not None]
        c_free_rate = (
            sum(1 for r in records if r["container_free"]) / len(records) if records else 1.0
        )

        report: dict[str, Any] = {
            "base_model": BASE_MODEL_ID,
            "adapter_repos": {
                role: self.cfg.repo_overrides.get(role, FLINTSTONE_ADAPTER_REPOS[role])
                for role in self.adapter_paths
            },
            "resolved_adapter_snapshots": {
                role: str(path).replace(str(Path.home()), "~")
                for role, path in self.adapter_paths.items()
            },
            "mode": self.cfg.mode,
            "requested_records": total,
            "num_records": len(records),
            "elapsed_seconds": elapsed,
            "records_per_minute": round(60.0 * len(records) / max(elapsed, 1e-3), 2),
            "container_free_rate": round(c_free_rate, 4),
            "mean_steno_score": (
                round(sum(r["steno_score"] for r in steno_rows) / len(steno_rows), 4)
                if steno_rows
                else 0.0
            ),
            "mean_token_entropy_nats": (
                round(
                    sum(r["mean_token_entropy_nats"] for r in steno_rows) / len(steno_rows),
                    4,
                )
                if steno_rows
                else 0.0
            ),
            "mean_verdict_p_hard_ok": (
                round(
                    sum(float(r["verdict_p_hard_ok"]) for r in verdict_rows) / len(verdict_rows),
                    4,
                )
                if verdict_rows
                else 0.0
            ),
            "pipeline_counts": dict(Counter(r["pipeline"] for r in records)),
            "grounding_mode_counts": dict(Counter(r["grounding_mode"] for r in records)),
            "language_counts": dict(Counter(r["target_language"] for r in records)),
        }
        return records, report


def run_generation_pipeline(
    cfg: FlintStoneConfig,
    *,
    out_dir: str | Path,
    push_to_hub: str | None = None,
    private: bool = False,
) -> dict[str, Any]:
    """High-level entry point: pull HF LoRAs -> synthesize -> write Parquet -> optional HF upload."""
    engine = FlintStoneEngine(cfg)
    records, report = engine.generate_corpus()
    paths = write_dataset_bundle(records, report, out_dir, repo_id=push_to_hub)
    hub_url: str | None = None
    if push_to_hub:
        hub_url = publish_dataset_to_hub(out_dir, push_to_hub, private=private)
        report["published_hub_url"] = hub_url
        paths["report"].write_text(
            __import__("json").dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return {
        "num_records": len(records),
        "paths": {k: str(v) for k, v in paths.items()},
        "hub_url": hub_url,
        "report": report,
    }
