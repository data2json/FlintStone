# FlintStone — 5-LoRA Synthetic Pre-Training Data Forge

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Base Model: Qwen/Qwen3.5-4B](https://img.shields.io/badge/Base_Model-Qwen%2FQwen3.5--4B-6f42c1.svg)](https://huggingface.co/Qwen/Qwen3.5-4B)
[![Hugging Face Collection](https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Collection-FlintStone%20Suite-ffb000.svg)](https://huggingface.co/collections/essobi/flintstone-5-lora-synthetic-pre-training-data-forge-6b30812b3195a1105bd601c2)

**FlintStone** is an open-source (`Apache-2.0`) synthetic pre-training corpus forge built on a single co-resident `Qwen/Qwen3.5-4B` `vLLM` engine with **5 specialized LoRA adapters**.

Inspired by [PleiAs](https://huggingface.co/PleIAs)'s [***It's All Training*** (`arXiv:2609.37891`)](https://arxiv.org/abs/2609.37891) ([**SYNTH**](https://huggingface.co/datasets/PleIAs/SYNTH) / [**BAGUETTOTRON**](https://huggingface.co/PleIAs/Baguettotron), NeurIPS 2026)—which collapses pre-, mid-, and post-training into a single synthetic next-token stream—**FlintStone** reproduces the 6-axis constraint-prior query generator and 7 SYNTH stenographic task adapters while extending them with **Causal RLVR `Q -> I -> A` Blueprint Planning (`94.16%` GSM8K)**, **20-domain frontier reasoning (`97.73%` `OpenFrontier-10K` QAG)**, **container-free 15-language answering**, and **1-token Platt-calibrated corpus filtering**—all running simultaneously on a **single 24 GB GPU**.

> [!NOTE]
> **Foundational Credit — PleiAs *It's All Training* (NeurIPS 2026):** FlintStone is an independent open-source (`Apache-2.0`) reproduction and `Q -> I -> A` RLVR extension of the auxiliary generation recipe introduced in [***It's All Training*** (`arXiv:2609.37891`)](https://arxiv.org/abs/2609.37891), building on the ideas behind [**`PleIAs/SYNTH`**](https://huggingface.co/datasets/PleIAs/SYNTH) and the [**`PleIAs/Baguettotron`**](https://huggingface.co/PleIAs/Baguettotron) ([`600m`](https://huggingface.co/PleIAs/baguettotron-600m) / [`MoE`](https://huggingface.co/PleIAs/Baguettotron-MoE)) model suite.

---

## 1. The 5 Co-Resident `FlintStone-4B` Adapters

All 5 LoRA adapters target `Qwen/Qwen3.5-4B`'s language-model layers (`self_attn`, `linear_attn` Gated DeltaNet, and `mlp`) with **zero tokenizer vocabulary modifications**, allowing stock `vLLM` (`--enable-lora --max-loras 5 --max-lora-rank 64`) to hot-switch across all 5 stages at ~2,000 decode tok/s on a single RTX 4090:

| Hugging Face Repo | Stage & Role | Rank | Holdout Benchmark Highlights |
|---|---|---:|---|
| [`essobi/FlintStone-4B-Query`](https://huggingface.co/essobi/FlintStone-4B-Query) | **Stage 0** — 6-axis SYNTH constraint-prior query generator (`80% positive / 10% negative / 5% absurd / 5% ambiguous`, 15 languages) | `r=32` | **`55.83%`** 4-class strict holdout yield (**`5.0×`** on `ambiguous`, `60.0%` `negative`, `70.0%` `absurd`) |
| [`essobi/FlintStone-4B-Instruct`](https://huggingface.co/essobi/FlintStone-4B-Instruct) | **Stage 1** — Causal RLVR-GRPO blind blueprint planner (`(<TEXT>, Q) -> I` & standalone `Q -> I`, Cholesky Greedy MAP `k-DPP`) | `r=64` | **`94.16%`** GSM8K (`Q->I->A`, `k-DPP k=3`); **`92.57%`** greedy `k=1` in **`475.6` CoT tokens** (`-37.1%` tokens) |
| [`essobi/FlintStone-4B-Reasoning`](https://huggingface.co/essobi/FlintStone-4B-Reasoning) | **Stage 2A** — 20-domain SYNTH + `OpenFrontier-10K` stenographic `<think>` + live `vLLM` `logprobs=20` Shannon entropy `⟨H≈X.X⟩` solver | `r=64` | **`97.73%`** `OpenFrontier-10K` QAG (`86/88`); **`93.10%`** 1-stage GSM8K; **`77.86%`** 7-task SYNTH `hard_ok` |
| [`essobi/FlintStone-4B-Answer`](https://huggingface.co/essobi/FlintStone-4B-Answer) | **Stage 2B** — Container-free 15-language `<TEXT>`-grounded responder (`(<TEXT>, Q, I) -> A`) | `r=32` | **`95.83%`** gated `hard_ok` on 120-row 15-lang Wikipedia holdout; **`5×` lower** technical container leak |
| [`essobi/FlintStone-4B-Verdict`](https://huggingface.co/essobi/FlintStone-4B-Verdict) | **Stage 3** — 1-token Platt-calibrated `Yes`/`No` grounding & corpus quality filter (`platt_calibration.json`) | `r=16` | **`0.8058` AUROC**, `0.0718` Brier, `0.0600` ECE (**`95.8–96.7%`** kept `hard_ok` at 20% abstention) |

- **Hugging Face Collection (5 LoRAs + Sample Corpus):** [`essobi/flintstone-5-lora-synthetic-pre-training-data-forge`](https://huggingface.co/collections/essobi/flintstone-5-lora-synthetic-pre-training-data-forge-6b30812b3195a1105bd601c2)
- **End-to-End Sample Corpus on Hugging Face (`CC-BY-4.0`):** [`essobi/FlintStone-Sample-Corpus`](https://huggingface.co/datasets/essobi/FlintStone-Sample-Corpus)

---

## 2. Pipeline Architecture

```mermaid
flowchart LR
    SEED["Seed Passages & Frontier Prompts\n(Built-in 24-seed starter or --seeds JSONL)"]
    Q["FlintStone-4B-Query (r=32)\n6-Axis Constraint Priors\n80/10/5/5 Grounding + 15 Langs"]
    I["FlintStone-4B-Instruct (r=64)\nBlind Grounding Diagnosis +\nRLVR Blueprint I + k-DPP"]
    R["FlintStone-4B-Reasoning (r=64)\nEnglish Steno <think> ├─/∴/●/⚠ +\nLive vLLM logprobs=20 ⟨H≈X.X⟩"]
    A["FlintStone-4B-Answer (r=32)\nContainer-Free 15-Lang\nStandalone Responder"]
    V["FlintStone-4B-Verdict (r=16)\n1-Token Platt p_hard_ok Gate\n+ Container Regex Guard"]
    HUB["Parquet + Dataset Card\nhuggingface.co/datasets/..."]

    SEED -->|"Track 1: synth_steno\n(7 SYNTH Task Adapters)"| Q
    Q --> R
    SEED -->|"Track 2: grounded_qia\n(4-Mode <TEXT> Grounded)"| Q
    Q --> I --> A --> V
    SEED -->|"Track 3: standalone_qia\n(RLVR Q -> I -> A)"| I
    I --> R
    R --> HUB
    V --> HUB
```

### Stenographic `<think>` + Empirical Shannon Entropy (`⟨H≈X.X⟩`)

Instead of verbose conversational chain-of-thought (which inflates token budgets by `3–5×`), `FlintStone-4B-Reasoning` thinks in compact English Unicode stenography inside `<think>...</think>` while `flintstone.steno.calibrate_trace_entropy` replaces/injects `⟨H≈X.X⟩` tags using the **actual renormalized top-20 token Shannon entropy (in nats)** emitted by `vLLM` at each branch point:

- **Tree & Logic:** `├─`, `└─` (hierarchical decomposition), `→` (derivation), `↺` (backtrack), `∴` (final commitment before `</think>`)
- **Epistemic Calibration:** `●` (grounded/certain), `◐` (partial/hedged), `○` (missing/unrecorded), `⚠` (false premise or source conflict)
- **Verification & Entropy:** `□` (to check), `⊡` (checked), `✓` (confirmed), `⟨H≈X.X⟩` (empirical branch uncertainty in nats)

---

## 3. Installation & End-to-End Quickstart

```bash
git clone https://github.com/data2json/FlintStone.git
cd FlintStone
pip install -e ".[gpu]"
```

### A. Generate a Pre-Training Corpus & Upload Directly to Hugging Face Hub

`flintstone generate` automatically downloads all 5 `essobi/FlintStone-4B-*` LoRA snapshots from Hugging Face Hub, runs batched multi-LoRA `vLLM` generation across your chosen track (`synth_steno`, `grounded_qia`, `standalone_qia`, or `all`), writes Zstandard-compressed Parquet (`data/train-00000-of-00001.parquet`) + `corpus.jsonl` + `generation_report.json` + an auto-configured HF `README.md` Dataset Card, and uploads the dataset to Hugging Face Hub:

```bash
# Authenticate once with Hugging Face CLI (`hf auth login` or `export HF_TOKEN=...`)
flintstone generate \
  --mode all \
  --num-records 48 \
  --out-dir ./runs/flintstone_demo \
  --push-to-hub <your-hf-username>/FlintStone-Sample-Corpus
```

Bring your own seed passages/prompts with `--seeds my_seeds.jsonl` (each JSON line accepts `id`, `domain`, `title`, `passage`, and optional `frontier_query` / `arithmetic_problem`).

### B. Re-Publish an Existing Local Output Bundle to Hugging Face

```bash
flintstone publish \
  --out-dir ./runs/flintstone_demo \
  --repo-id <your-hf-username>/FlintStone-Sample-Corpus
```

### C. Prefetch Adapters or Launch an OpenAI-Compatible Multi-LoRA `vLLM` Server

```bash
# Prefetch all 5 LoRAs from Hugging Face Hub and print snapshot paths:
flintstone download

# Serve Qwen/Qwen3.5-4B with all 5 FlintStone LoRAs hot-mounted on :8000:
flintstone serve --port 8000
```

---

## 4. Benchmark Summary (`Qwen/Qwen3.5-4B`)

### GSM8K Full Test Split (`n = 1,319`)

| Pipeline / Configuration | Stage 1 (`I`) Sampling | Stage 2 (`A`) Sampling | GSM8K Accuracy | Mean CoT Tokens |
|---|---|---|---:|---:|
| `Qwen/Qwen3.5-4B` (Frozen Base) | — | Greedy `T=0.0` | `89.39%` (`1,179`) | `800.1` |
| Direct CoT RLVR Baseline | — | Greedy `T=0.0` | `90.07%` (`1,188`) | `618.5` |
| **FlintStone `Q -> I -> A` (Stochastic `k=1`)** | `T=0.7, top_p=0.80, top_k=20, pp=1.5` | `T=0.6, top_p=0.95, top_k=20, pp=0.0` | **`92.34%` (`1,218`)** | **`482.7`** |
| **FlintStone `Q -> I -> A` (Greedy `k=1`)** | Greedy `T=0.0` | Greedy `T=0.0` | **`92.57%` (`1,221`)** | **`475.6` (`-37.1%`)** |
| **FlintStone `Reasoning` (1-Stage `Q -> A`)** | — | Greedy `T=0.0` | **`93.10%` (`1,228`)** | `756.2` |
| **FlintStone `Q -> I -> A` (`k-DPP k=3` Maj Vote)** | `M=5 -> k-DPP k=3` | Greedy `T=0.0` | **`94.16%` (`1,242`)** | **`492.2`** |

### Multi-Domain & Multilingual Grounding Holdouts

- **`OpenFrontier-10K` 11-Domain Unseen Holdout (`n = 88`):** **`97.73%` (`86 / 88`)** reference QAG accuracy (`+44.32 pp` over `base Qwen3.5-4B` `53.41%`), `98.86%` stenographic audit pass.
- **15-Language Wikipedia 4-Mode Grounded Holdout (`n = 120`):** **`95.83%`** verdict-gated `hard_ok` across `positive`, `negative`, `absurd`, and `ambiguous` slices.
- **7-Task SYNTH Unseen Holdout (`n = 140`):** **`77.86%`** strict deterministic verifier `hard_ok` (`+62.86 pp` over `base Qwen3.5-4B` `15.00%`).

---

## 5. Running Tests

```bash
pytest -q
ruff check src tests
```

## License

Code and all 5 `FlintStone-4B-*` LoRA adapters are released under **Apache-2.0**. Generated sample corpora are released under **CC-BY-4.0**.
