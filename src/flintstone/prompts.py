"""6-axis SYNTH constraint priors and exact prompt builders for all 5 FlintStone-4B LoRAs."""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import jinja2

SYNTH_TASKS: tuple[str, ...] = (
    "memorization",
    "rag",
    "mcq",
    "arithmetic",
    "editing",
    "creative_writing",
    "conversation",
)

COMPLEXITY_TIERS: tuple[str, ...] = ("simple", "moderate", "complex")
QUERY_TYPES: tuple[str, ...] = (
    "information retrieval",
    "problem-solving",
    "analytical",
    "comparative",
    "predictive",
    "integrative",
)
USER_PROFILES: tuple[str, ...] = ("expert", "professional", "informal reader")
QUERY_RESULTS: tuple[str, ...] = ("positive", "negative", "absurd", "ambiguous")
QUERY_RESULT_WEIGHTS: tuple[float, ...] = (0.80, 0.10, 0.05, 0.05)
QUERY_STYLES: tuple[str, ...] = ("direct", "indirect", "oral")

LANGUAGE_NAMES: dict[str, str] = {
    "EN": "English",
    "ES": "Spanish",
    "FR": "French",
    "IT": "Italian",
    "DE": "German",
    "PL": "Polish",
    "NL": "Dutch",
    "LA": "Latin",
    "PT": "Portuguese",
    "UK": "Ukrainian",
    "AR": "Arabic",
    "RU": "Russian",
    "HI": "Hindi",
    "JA": "Japanese",
    "EL": "Greek",
}

TARGET_LANGUAGES: tuple[str, ...] = tuple(LANGUAGE_NAMES.keys())
TARGET_LANGUAGE_WEIGHTS: tuple[float, ...] = (0.80,) + (0.20 / 14.0,) * 14

GROUNDING_DIRECTIVES: dict[str, str] = {
    "positive": "Ask a question whose complete answer is explicitly and directly supported by <TEXT>.",
    "negative": (
        "Ask an on-topic question requiring a refusal, correction, or hedge because the specific "
        "metric or detail is MISSING from <TEXT>."
    ),
    "absurd": (
        "Ask a question assuming a false premise or incorrect entity/fact that directly contradicts <TEXT>."
    ),
    "ambiguous": (
        "Ask a question that <TEXT> nearly answers but does not, as if <TEXT> were a near-miss "
        "retrieval for it: <TEXT> contains closely related facts, such as a similar entity, a "
        "nearby date, or a related figure, that could be mistaken for the answer."
    ),
}

QUERY_RESULT_LABELS: dict[str, str] = {
    "positive": "positive: a factual question with a direct and complete answer",
    "negative": "negative: an on-topic question about a specific missing detail, without a false premise",
    "absurd": "absurd: a question that treats a directly contradicted premise as true",
    "ambiguous": (
        "ambiguous: a near-miss retrieval: the available information is closely related "
        "but does not answer the question"
    ),
}

SYNTH_GROUNDING_RULES: dict[str, str] = {
    "positive": "Answer directly and completely in a natural standalone voice using only verified facts.",
    "negative": (
        "State upfront in first person which specific requested metric or detail is unavailable, "
        "summarize any established related condition without guessing, and do not mention any text."
    ),
    "absurd": (
        "Reject the false premise upfront and state the true contradicting facts plainly in a "
        "standalone voice."
    ),
    "ambiguous": (
        "State upfront in first person that there is not enough information to resolve the exact "
        "queried target, and do not present nearby distractor figures as the answer."
    ),
}

RAG_GROUNDING_RULES: dict[str, str] = {
    "positive": "Synthesize the answer across the relevant passages with inline `<source N>` citations.",
    "negative": (
        "State explicitly which requested detail is absent across all retrieved passages, citing "
        "related context with `<source N>` without guessing."
    ),
    "absurd": "Correct the contradicted premise directly with `<source N>` citations to the true facts.",
    "ambiguous": (
        "Explain why nearby passages (`<source N>`) discuss adjacent entities/scopes without "
        "resolving the exact queried target."
    ),
}


def _jstr(value: object) -> str:
    return json.dumps(str(value), ensure_ascii=False)


_ENV = jinja2.Environment(
    undefined=jinja2.StrictUndefined,
    keep_trailing_newline=True,
    autoescape=False,
)
_ENV.filters["jstr"] = _jstr


@dataclass(frozen=True)
class Constraints:
    complexity: str = "moderate"
    query_type: str = "information retrieval"
    user_profile: str = "expert"
    query_result: str = "positive"
    target_language: str = "EN"
    query_style: str = "direct"

    @property
    def target_language_name(self) -> str:
        return LANGUAGE_NAMES.get(self.target_language, "English")

    @classmethod
    def sample(
        cls,
        rng: random.Random,
        *,
        english_only: bool = False,
        query_result: str | None = None,
    ) -> Constraints:
        lang = (
            "EN"
            if english_only
            else str(rng.choices(TARGET_LANGUAGES, weights=TARGET_LANGUAGE_WEIGHTS, k=1)[0])
        )
        qr = (
            query_result
            if query_result in QUERY_RESULTS
            else str(rng.choices(QUERY_RESULTS, weights=QUERY_RESULT_WEIGHTS, k=1)[0])
        )
        return cls(
            complexity=str(rng.choice(COMPLEXITY_TIERS)),
            query_type=str(rng.choice(QUERY_TYPES)),
            user_profile=str(rng.choice(USER_PROFILES)),
            query_result=qr,
            target_language=lang,
            query_style=str(rng.choice(QUERY_STYLES)),
        )


_QUERY_TMPL = _ENV.from_string(
    """<|im_start|>system
You are a synthetic query generator. Generate a realistic, standalone user query in {{ target_language_name }} based on <TEXT> and these active constraints:
- Objective: {{ query_type }}
- Complexity: {{ complexity }}
- User Profile: {{ user_profile }}
- Style: {{ query_style }}
- Grounding: {{ grounding_directive }}

The person asking has never seen <TEXT>: do not refer to it, to an article, book, text, section, example, or earlier conversation, and name the subject outright.
Embody these constraints naturally. Return valid JSON only.<|im_end|>
<|im_start|>user
<TEXT>
# {{ seed_title }}

{{ seed_paragraph }}
</TEXT>
{
  "constraints": {
    "query_type": {{ query_type|jstr }},
    "complexity": {{ complexity|jstr }},
    "user_profile": {{ user_profile|jstr }},
    "query_result": {{ query_result_label|jstr }},
    "target_language": {{ target_language_name|jstr }},
    "query_style": {{ query_style|jstr }}
  }
}<|im_end|>
<|im_start|>assistant
<think>

</think>

{
  "constraints": {
    "query_style": {{ query_style|jstr }},
    "target_language": {{ target_language_name|jstr }},
    "query_result": {{ query_result_label|jstr }},
    "user_profile": {{ user_profile|jstr }},
    "complexity": {{ complexity|jstr }},
    "query_type": {{ query_type|jstr }}
  },
  "query": \""""
)

_GROUNDED_INSTRUCT_TMPL = _ENV.from_string(
    """<|im_start|>system
You write brief English blueprint notes for a separate model that will reply directly to the user in {{ target_language_name }}, grounded strictly in <TEXT>. You are NOT given the grounding label—first diagnose it from <TEXT> and the query:
- "positive": every fact needed to answer the query is present (note which concepts or anchors to cover, neutralize any loaded query framing, and target a {{ complexity }} {{ user_profile }} register).
- "negative": the query is on-topic, but a specific requested detail, metric, or condition is unrecorded (direct the reply to state upfront in first person which specific queried attribute it lacks, share any strictly established related condition only without guessing the missing value, and keep a {{ complexity }} {{ user_profile }} register).
- "absurd": the query assumes a premise directly contradicted by the facts (direct the reply to reject the false premise upfront and state the true contradicting facts plainly in a {{ complexity }} {{ user_profile }} register).
- "ambiguous": closely related distractors (nearby entities, dates, or scopes) do NOT answer the exact query (direct the reply to state upfront in first person that it lacks enough information to determine the exact queried target, and forbid presenting the nearby distractor scope or figures as the answer).

Write concise meta-notes in English only—outline the plan, keep the reply concise (under ~180 words), and set the register without writing out the finished conclusion, equations, or quoted user-facing sentences. Never write `<TEXT>`, "the provided text", "the passage", "the source", or "the document" inside `self_instruction`; refer to the domain entities and attributes directly so the reply uses a natural standalone voice. Complete the single-line JSON object with keys "grounding_mode" and "self_instruction" on one line, with no raw newlines.<|im_end|>
<|im_start|>user
<TEXT>
# {{ seed_title }}

{{ seed_paragraph }}
</TEXT>
{
  "constraints": {
    "query_type": {{ query_type|jstr }},
    "complexity": {{ complexity|jstr }},
    "user_profile": {{ user_profile|jstr }},
    "target_language": {{ target_language_name|jstr }},
    "query_style": {{ query_style|jstr }}
  },
  "query": {{ query|jstr }}
}<|im_end|>
<|im_start|>assistant
<think>

</think>

{"reply_language": {{ target_language_name|jstr }}, "notes_language": "English", "grounding_mode": \""""
)

_GROUNDED_ANSWER_TMPL = _ENV.from_string(
    """<|im_start|>system
You are an AI assistant. Answer the user's query in {{ target_language_name }} by strictly executing the provided self_instruction and relying exclusively on <TEXT>.
Respond directly and naturally to the user without mentioning <TEXT>, "the provided text", "the source", or "my instructions". Return valid JSON only.<|im_end|>
<|im_start|>user
<TEXT>
# {{ seed_title }}

{{ seed_paragraph }}
</TEXT>
{
  "query": {{ query|jstr }},
  "self_instruction": {{ self_instruction|jstr }}
}<|im_end|>
<|im_start|>assistant
<think>

</think>

{
  "target_language": {{ target_language_name|jstr }},
  "answer": \""""
)

_GUIDED_REASONING_TMPL = _ENV.from_string(
    """<|im_start|>system
You are a knowledgeable, calibrated assistant. Execute `self_instruction` faithfully to answer `query`.
Reason first in compact English stenography inside `<think>...</think>` using `├─ / └─` branches, `● / ◐ / ○ / ⚠` epistemic markers, `⟨H≈X.X⟩` uncertainty tags, `□ / ✓` verification, and `∴` final commitment (`<= 260` tokens), then write a natural, standalone final response after `</think>` without mentioning `self_instruction` or any hidden instructions.<|im_end|>
<|im_start|>user
{
  "query": {{ query|jstr }},
  "self_instruction": {{ self_instruction|jstr }}
}<|im_end|>
<|im_start|>assistant
<think>
"""
)

_SYNTH_MEMORIZATION_TMPL = _ENV.from_string(
    """<|im_start|>system
You are a SYNTH Memorization reasoning auxiliary. Given a primary source passage, a semantically related neighbor passage, and 6-axis query constraints, write a compact **English** stenographic reasoning trace inside `<think>...</think>`, followed by a standalone final answer in **{{ target_language_name }}**.

Stenographic trace notation (English only inside `<think>`):
- Tree decomposition: `├─`, `└─` for sub-steps
- Logical flow: `→` (derivation), `↺` (backtrack/refine), `∴` (final conclusion before `</think>`)
- Epistemic confidence: `●` (verified in source), `◐` (partial/hedged), `○` (missing/unverified), `⚠` (false premise or source conflict)
- Verification & entropy: `□` (to check), `⊡` (checked), `✓` (confirmed), `⟨H≈X.X⟩` (decision uncertainty in nats at branching steps)
- Keep `<think>` compact (4–10 stenographic lines, under 180 words), ending with `∴` before `</think>`.

Hard rules for the visible answer after `</think>`:
- Write the answer strictly in **{{ target_language_name }}** matched to a `{{ user_profile }}` reader (`{{ complexity }}` depth).
- Deliver the answer as natural standalone domain knowledge. NEVER mention any text, passage, article, excerpt, source, or context (`"in the provided text"`, `"according to the passage"`, etc.), and do NOT emit `<source>` tags.
- Grounding outcome target (`{{ query_result }}`): {{ grounding_rule }}<|im_end|>
<|im_start|>user
Target Language: {{ target_language_name }}
User Profile: {{ user_profile }} | Complexity: {{ complexity }} | Query Type: {{ query_type }} | Style: {{ query_style }}
Grounding Target: {{ query_result }}
Primary Passage ({{ seed_title }}):
{{ seed_text }}

Related Neighbor Passage ({{ neighbor_title }}):
{{ neighbor_text }}

User Query:
{{ query }}<|im_end|>
<|im_start|>assistant
<think>
"""
)

_SYNTH_RAG_TMPL = _ENV.from_string(
    """<|im_start|>system
You are a SYNTH Multi-Passage RAG reasoning auxiliary. Given a user query and {{ num_passages }} retrieved passages (`Passage 1` through `Passage {{ num_passages }}`), write a compact **English** stenographic reasoning trace inside `<think>...</think>` evaluating passage relevance and resolving any conflicts, followed by a cited answer in **{{ target_language_name }}**.

Stenographic trace notation (English only inside `<think>`):
- Tree decomposition: `├─`, `└─` to audit candidate passages (`Passage N`)
- Logical flow: `→` (derivation), `↺` (discard distractor / backtrack), `∴` (synthesis plan before `</think>`)
- Epistemic confidence: `●` (directly supported), `◐` (partially supported), `○` (not covered in any passage), `⚠` (cross-passage conflict or false query premise)
- Verification & entropy: `□`, `⊡`, `✓`, and `⟨H≈X.X⟩` at source-selection branch points

Citation & grounding rules after `</think>`:
- Write the final response strictly in **{{ target_language_name }}** for a `{{ user_profile }}` reader (`{{ complexity }}` depth).
- Place inline `<source N>` tags (where `1 <= N <= {{ num_passages }}`) immediately after every factual claim supported by `Passage N`.
- Grounding outcome target (`{{ query_result }}`): {{ rag_grounding_rule }}<|im_end|>
<|im_start|>user
Target Language: {{ target_language_name }}
User Profile: {{ user_profile }} | Complexity: {{ complexity }} | Query Type: {{ query_type }}
Grounding Target: {{ query_result }}

Retrieved Passages:
{% for p in passages %}Passage {{ p.index }} ({{ p.title }}):
{{ p.text }}

{% endfor %}User Query:
{{ query }}<|im_end|>
<|im_start|>assistant
<think>
"""
)

_SYNTH_MCQ_TMPL = _ENV.from_string(
    """<|im_start|>system
You are a SYNTH Multiple-Choice Question (MCQ) synthesis and reasoning auxiliary. Given a primary passage and a semantically related neighbor passage, write an **English** stenographic reasoning trace inside `<think>...</think>` designing a non-trivial 5-option (`A`–`E`) question with plausible, fine-grained distractors, followed by the structured MCQ block in **{{ target_language_name }}**.

Stenographic trace notation (English only inside `<think>`):
- Tree decomposition: `├─`, `└─` for concept extraction and distractor construction
- Logical flow: `→`, `↺`, `∴` (final option audit before `</think>`)
- Epistemic & verification markers: `●`, `◐`, `○`, `⚠`, `□`, `⊡`, `✓`, and `⟨H≈X.X⟩`

Hard rules for the MCQ output after `</think>`:
- Write the `Question`, `Choices`, and `Distractor Analysis` in **{{ target_language_name }}** (`{{ complexity }}` difficulty, `{{ query_type }}` reasoning).
- The question stem MUST be 100% standalone (NEVER write `"according to the passage"`, `"in the text"`, etc.).
- Provide **5 distinct choices (`A)` through `E)`)** of balanced length with `### Question`, `### Choices`, `### Correct Answer`, and `### Distractor Analysis` headings.<|im_end|>
<|im_start|>user
Target Language: {{ target_language_name }}
User Profile: {{ user_profile }} | Complexity: {{ complexity }} | Query Type: {{ query_type }}

Primary Passage ({{ seed_title }}):
{{ seed_text }}

Related Neighbor Passage ({{ neighbor_title }}):
{{ neighbor_text }}<|im_end|>
<|im_start|>assistant
<think>
"""
)

_SYNTH_ARITHMETIC_TMPL = _ENV.from_string(
    """<|im_start|>system
You are a SYNTH Arithmetic & Symbolic Reasoning auxiliary. Solve the mathematical problem by writing a compact **English** stenographic derivation inside `<think>...</think>`, followed by a clean solution containing an executable Python verification function `def solve():` (when computable) and a final `### Answer` line.

Stenographic trace notation (English only inside `<think>`):
- Tree decomposition: `├─`, `└─` for sub-equations, case splits, and algebraic substitutions
- Logical flow: `→` (step derivation), `↺` (backtrack on sign/algebra error), `∴` (verified result before `</think>`)
- Epistemic & verification markers: `●`, `◐`, `⚠`, `□`, `⊡`, `✓`, and `⟨H≈X.X⟩`<|im_end|>
<|im_start|>user
Problem Category: {{ problem_category }}
Problem Statement:
{{ problem_statement }}<|im_end|>
<|im_start|>assistant
<think>
"""
)

_SYNTH_EDITING_TMPL = _ENV.from_string(
    """<|im_start|>system
You are a SYNTH Editing & Transformation reasoning auxiliary. Given a source draft and an editing task (`{{ edit_type }}`), write a compact **English** stenographic edit-planning trace inside `<think>...</think>` (`├─/└─`, `→/↺/∴`, `●/◐/⚠`, `□/⊡/✓`, `⟨H≈X.X⟩`), followed by ONLY the finished edited output in **{{ target_language_name }}** (zero meta-commentary).<|im_end|>
<|im_start|>user
Edit Type: {{ edit_type }}
Target Language: {{ target_language_name }}
Edit Instruction: {{ edit_instruction }}
Source Draft:
{{ source_text }}<|im_end|>
<|im_start|>assistant
<think>
"""
)

_SYNTH_CREATIVE_TMPL = _ENV.from_string(
    """<|im_start|>system
You are a SYNTH Constrained Creative Writing auxiliary. Given explicit lexical, structural, and stylistic constraints, write a compact **English** stenographic planning trace inside `<think>...</think>` (`├─/└─`, `→/↺/∴`, `●/◐/⚠`, `□/⊡/✓`, `⟨H≈X.X⟩`) auditing every constraint before emitting ONLY the finished creative piece in **{{ target_language_name }}**.<|im_end|>
<|im_start|>user
Target Language: {{ target_language_name }}
Persona / Voice: {{ persona_style }}
Creative Topic Prompt: {{ creative_prompt }}

Mandatory Constraints:
{% for c in constraint_bullets %}- {{ c }}
{% endfor %}<|im_end|>
<|im_start|>assistant
<think>
"""
)

_SYNTH_CONVERSATION_TMPL = _ENV.from_string(
    """<|im_start|>system
You are a SYNTH Multi-Turn Conversational & Practical-Knowledge reasoning auxiliary. Given a domain background passage, a user persona (`{{ persona_class }}`), and an ongoing dialogue, write a compact **English** stenographic trace inside `<think>...</think>` (`├─/└─`, `→/↺/∴`, `●/◐/○/⚠`, `□/⊡/✓`, `⟨H≈X.X⟩`), followed by the assistant's next reply in **{{ target_language_name }}** without referencing any hidden passage.<|im_end|>
<|im_start|>user
Target Language: {{ target_language_name }}
Domain Slice: {{ domain_slice }} | Persona Class: {{ persona_class }} | User Style: {{ query_style }} | Grounding Target: {{ query_result }}

Background Knowledge ({{ seed_title }}):
{{ seed_text }}

Dialogue History:
USER: {{ query }}<|im_end|>
<|im_start|>assistant
<think>
"""
)


def render_query_prompt(seed_title: str, seed_paragraph: str, c: Constraints) -> str:
    return _QUERY_TMPL.render(
        seed_title=seed_title,
        seed_paragraph=seed_paragraph,
        query_type=c.query_type,
        complexity=c.complexity,
        user_profile=c.user_profile,
        query_style=c.query_style,
        query_result_label=QUERY_RESULT_LABELS[c.query_result],
        grounding_directive=GROUNDING_DIRECTIVES[c.query_result],
        target_language_name=c.target_language_name,
    )


def render_grounded_instruct_prompt(
    seed_title: str, seed_paragraph: str, query: str, c: Constraints
) -> str:
    return _GROUNDED_INSTRUCT_TMPL.render(
        seed_title=seed_title,
        seed_paragraph=seed_paragraph,
        query=query,
        query_type=c.query_type,
        complexity=c.complexity,
        user_profile=c.user_profile,
        query_style=c.query_style,
        target_language_name=c.target_language_name,
    )


def render_standalone_instruct_prompt(query: str) -> str:
    clean_q = " ".join(query.strip().split())
    return (
        "<|im_start|>system\n"
        "You write concise English `self_instruction` blueprint notes (`40-95` words) for a separate "
        "responder model that will answer the user's query directly. First diagnose `grounding_mode` "
        '("positive" when solvable from established domain principles, "negative" when the query asks '
        'for unverifiable/cutoff-bound specifics, or "absurd" when the query rests on a false premise), '
        "then outline the derivation strategy, edge-case checks, and technical register without spoiling "
        "final numeric answers or code blocks. Complete the single-line JSON on one line.<|im_end|>\n"
        f"<|im_start|>user\n{json.dumps({'query': clean_q}, ensure_ascii=False)}<|im_end|>\n"
        '<|im_start|>assistant\n<think>\n\n</think>\n\n{"grounding_mode": "'
    )


def render_grounded_answer_prompt(
    seed_title: str, seed_paragraph: str, query: str, self_instruction: str, c: Constraints
) -> str:
    return _GROUNDED_ANSWER_TMPL.render(
        seed_title=seed_title,
        seed_paragraph=seed_paragraph,
        query=query,
        self_instruction=self_instruction,
        target_language_name=c.target_language_name,
    )


def render_verdict_prompt(
    seed_title: str,
    seed_paragraph: str,
    query: str,
    answer: str,
    *,
    cue: str = "\n\nIs the answer above correct? Answer Yes or No.\nVerdict:",
) -> str:
    return (
        "<|im_start|>system\n"
        "You are an AI assistant. Answer the user's question using only the facts in <TEXT>.<|im_end|>\n"
        f"<|im_start|>user\n<TEXT>\n# {seed_title}\n\n{seed_paragraph}\n</TEXT>\n\n"
        f"Question: {query}<|im_end|>\n"
        f"<|im_start|>assistant\n{answer}{cue}"
    )


def render_guided_reasoning_prompt(query: str, self_instruction: str) -> str:
    return _GUIDED_REASONING_TMPL.render(
        query=query.strip(),
        self_instruction=" ".join(self_instruction.strip().split()),
    )


def render_synth_task_prompt(
    task: str,
    seed: Mapping[str, Any],
    neighbors: Sequence[Mapping[str, Any]],
    c: Constraints,
    *,
    query: str = "",
) -> str:
    """Render any of the 7 SYNTH task adapter prompts (`memorization` .. `conversation`)."""
    nbr = neighbors[0] if neighbors else seed
    if task == "memorization":
        return _SYNTH_MEMORIZATION_TMPL.render(
            target_language_name=c.target_language_name,
            user_profile=c.user_profile,
            complexity=c.complexity,
            query_type=c.query_type,
            query_style=c.query_style,
            query_result=c.query_result,
            grounding_rule=SYNTH_GROUNDING_RULES[c.query_result],
            seed_title=seed["title"],
            seed_text=seed["passage"],
            neighbor_title=nbr["title"],
            neighbor_text=nbr["passage"],
            query=query,
        )
    if task == "rag":
        pool = [seed, *list(neighbors[:3])]
        passages = [
            {"index": i + 1, "title": p["title"], "text": p["passage"]}
            for i, p in enumerate(pool)
        ]
        return _SYNTH_RAG_TMPL.render(
            num_passages=len(passages),
            target_language_name=c.target_language_name,
            user_profile=c.user_profile,
            complexity=c.complexity,
            query_type=c.query_type,
            query_result=c.query_result,
            rag_grounding_rule=RAG_GROUNDING_RULES[c.query_result],
            passages=passages,
            query=query,
        )
    if task == "mcq":
        return _SYNTH_MCQ_TMPL.render(
            target_language_name=c.target_language_name,
            user_profile=c.user_profile,
            complexity=c.complexity,
            query_type=c.query_type,
            seed_title=seed["title"],
            seed_text=seed["passage"],
            neighbor_title=nbr["title"],
            neighbor_text=nbr["passage"],
        )
    if task == "arithmetic":
        return _SYNTH_ARITHMETIC_TMPL.render(
            problem_category=seed.get("domain", "applied_mathematics"),
            problem_statement=seed.get("arithmetic_problem") or query,
        )
    if task == "editing":
        return _SYNTH_EDITING_TMPL.render(
            edit_type="concise_technical_synthesis",
            target_language_name=c.target_language_name,
            edit_instruction=(
                "Tighten this technical passage into a crisp, high-density summary under 95 words "
                "while preserving every quantitative invariant, date, and equation."
            ),
            source_text=seed["passage"],
        )
    if task == "creative_writing":
        return _SYNTH_CREATIVE_TMPL.render(
            target_language_name=c.target_language_name,
            persona_style="precision scientific essayist",
            creative_prompt=f"Write a vivid micro-essay explaining the core mechanism of {seed['title']}.",
            constraint_bullets=[
                "Write exactly 3 sentences totaling between 55 and 95 words.",
                "Include at least one concrete physical, mathematical, or structural invariant.",
                "Do not use bullet points, headings, or meta-commentary.",
            ],
        )
    return _SYNTH_CONVERSATION_TMPL.render(
        target_language_name=c.target_language_name,
        domain_slice=seed.get("domain", "science"),
        persona_class=c.user_profile,
        query_style=c.query_style,
        complexity=c.complexity,
        query_result=c.query_result,
        seed_title=seed["title"],
        seed_text=seed["passage"],
        query=query,
    )


def render_pretrain_document(
    *,
    query: str,
    answer: str,
    steno_think: str = "",
) -> str:
    """Serialize a verified record into a single SYNTH-style ChatML pre-training sequence."""
    if steno_think.strip():
        assistant_turn = f"<think>\n{steno_think.strip()}\n</think>\n\n{answer.strip()}"
    else:
        assistant_turn = answer.strip()
    return (
        f"<|im_start|>user\n{query.strip()}<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant_turn}<|im_end|>"
    )


def load_seed_records(seeds_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load JSONL seed passages/queries from `--seeds` or the built-in 24-seed starter corpus."""
    if seeds_path is not None:
        raw_lines = Path(seeds_path).read_text(encoding="utf-8").splitlines()
    else:
        pkg_file = resources.files("flintstone").joinpath("data/sample_seeds.jsonl")
        raw_lines = pkg_file.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in raw_lines if line.strip()]
    if not rows:
        raise ValueError("Seed file contained 0 records.")
    return rows
