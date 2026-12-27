"""Stenographic trace validator, live vLLM Shannon entropy calibrator, guards, and k-DPP."""

from __future__ import annotations

import itertools
import json
import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

LOGICAL_MARKERS: tuple[str, ...] = ("→", "↺", "∴")
EPISTEMIC_CERTAIN_MARKERS: tuple[str, ...] = ("●", "∙")
EPISTEMIC_UNCERTAIN_MARKERS: tuple[str, ...] = ("◐", "○", "⚠")
EPISTEMIC_ALL_MARKERS: tuple[str, ...] = EPISTEMIC_CERTAIN_MARKERS + EPISTEMIC_UNCERTAIN_MARKERS
VERIFICATION_MARKERS: tuple[str, ...] = ("□", "⊡", "✓")
TREE_MARKERS: tuple[str, ...] = ("├─", "└─", "┌", "│")
GROUNDING_LABELS: tuple[str, ...] = ("positive", "negative", "absurd", "ambiguous")

ENTROPY_TAG_RE = re.compile(r"⟨H\s*≈\s*(\d+(?:\.\d+)?)⟩")
BRANCH_ANCHOR_RE = re.compile(r"(├─|└─|↺|⚠|→)")

_NON_EN_PROSE_SCRIPT_RE = re.compile(
    r"[\u0400-\u04FF"  # Cyrillic
    r"\u0600-\u06FF"  # Arabic
    r"\u0900-\u097F"  # Devanagari
    r"\u3040-\u30FF"  # Hiragana / Katakana
    r"\u4E00-\u9FFF"  # CJK Unified Ideographs
    r"\uAC00-\uD7AF]"  # Hangul
)

# 15-language meta-container leak detector (`"in the provided text"`, `"according to the passage"`, etc.)
CONTAINER_PHRASE_RE = re.compile(
    r"(<\/?TEXT>"
    r"|\b(?:the\s+)?(?:provided|given|supplied|attached|reference)\s+(?:[\w-]+\s+){0,3}"
    r"(?:text|texts|passage|excerpt|context|document|documentation|article|material|materials|information|paragraph|source|sources|seed|data|resources|notes|literature)\b"
    r"|\b(?:the\s+)?source\s+(?:[\w-]+\s+){0,2}"
    r"(?:text|passage|excerpt|document|documentation|article|material|materials|information|paragraph|data)\b"
    r"|\b(?:in|from|according\s+to|based\s+on|missing\s+from|absent\s+from)\s+the\s+"
    r"(?:text|passage|excerpt|article|source|material|paragraph|seed|documentation)"
    r"(?!\s+(?:code|file|files|editor|box|field|mode|string|format|encoding))\b"
    r"|\b(?:according\s+to|based\s+on|missing\s+from|absent\s+from)\s+the\s+(?:context|document)\b"
    r"|\bthe\s+(?:[\w-]+\s+)?(?:text|passage|excerpt|source|seed|documentation|material)\s+"
    r"(?:we\s+have|available|at\s+hand|does\s+not|doesn't|explicitly|only|states|mentions|indicates|lists|offers|provides|says|notes|describes|contains|specifies|lacks|shows|focuses)\b"
    r"|\b(?:ratione\s+textus|in\s+textu|ex\s+textu|secundum\s+textum"
    r"|texto\s+proporcionado|informaci[oó]n\s+proporcionada|en\s+el\s+texto|seg[uú]n\s+(?:el\s+texto|la\s+informaci[oó]n\s+proporcionada)"
    r"|texte\s+fourni|informations?\s+fournies?|dans\s+le\s+texte|selon\s+(?:le\s+texte|les?\s+informations?\s+fournies?)"
    r"|testo\s+fornito|informazioni\s+fornite|nel\s+testo|secondo\s+il\s+testo"
    r"|bereitgestellten?\s+(?:text|informationen)|im\s+text|laut\s+(?:dem\s+)?text"
    r"|podanym\s+tek[sś]cie|dostarczonym\s+tek[sś]cie|w\s+tek[sś]cie|wed[lł]ug\s+tekstu"
    r"|verstrekte\s+(?:tekst|informatie)|in\s+de\s+tekst|volgens\s+de\s+tekst"
    r"|texto\s+fornecido|informa[cç][oõ]es\s+fornecidas|no\s+texto|segundo\s+o\s+texto"
    r"|наданому\s+(?:тексті|матеріалі)|у\s+(?:наданому\s+)?тексті|згідно\s+з\s+текстом"
    r"|предоставленном\s+(?:тексте|материале)|в\s+(?:предоставленном\s+)?тексте|согласно\s+тексту"
    r"|παρεχόμενο\s+κείμενο|στο\s+κείμενο|σύμφωνα\s+με\s+το\s+κείμενο)\b"
    r"|في\s+النص|النص\s+المقدم|المعلومات\s+المقدمة|حسب\s+النص"
    r"|प्रदत्त\s+(?:पाठ|जानकारी)|प्रदान\s+(?:किए\s+गए|की\s+गई)\s+(?:जानकारी|पाठ)|टेक्स्ट\s+में|मूल\s+स्रोत"
    r"|提供された(?:テキスト|情報|資料|文章)|テキストに(?:は|よると)|文中"
    r"|\b(?:my|the)\s+instructions\b"
    r"|\bself_instruction\b)",
    re.IGNORECASE,
)

META_QUERY_RE = re.compile(
    r"\b(?:according\s+to\s+the\s+(?:article|passage|text|author|book|section)"
    r"|the\s+(?:article|passage|text|excerpt|example)\s+(?:mentions|states|says|describes|shows)"
    r"|in\s+the\s+(?:above|following|provided)\s+(?:article|passage|text|excerpt|example))\b",
    re.IGNORECASE,
)

# Consume valid JSON escapes untouched; double any lone LaTeX backslashes (\frac, \theta, \beta, etc.)
_JSON_ESCAPE_FIX = re.compile(r'\\(["\\/n]|u[0-9a-fA-F]{4}|t(?![A-Za-z]))|\\')
_SOLVED_EQUATION_RE = re.compile(r"\b\d+(?:\.\d+)?\s*[+\-*/×÷]\s*\d+(?:\.\d+)?\s*=\s*-?\d+")
_SPOILER_ANSWER_CUE_RE = re.compile(
    r"\b(?:final\s+answer\s+is|the\s+answer\s+is|result\s+is|equals)\s+-?\d+(?:\.\d+)?\b",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class StenoAudit:
    """Structured audit of an English `<think>...</think>` stenographic trace."""

    valid_structure: bool
    english_ok: bool
    has_logical: bool
    has_conclusion: bool
    has_epistemic: bool
    has_certain_marker: bool
    has_uncertain_marker: bool
    epistemic_aligned: bool
    has_verification: bool
    has_tree: bool
    entropy_values: tuple[float, ...]
    family_count: int
    steno_score: float
    hard_steno_ok: bool


def has_container_phrase(text: str | None) -> bool:
    """True when `text` leaks meta-container references (`<TEXT>`, `the provided text`, etc.)."""
    return bool(text and CONTAINER_PHRASE_RE.search(text))


def is_clean_standalone_query(query: str | None) -> bool:
    """Deterministic hygiene filter for synthesized Stage-0 user queries."""
    if not query:
        return False
    q = query.strip()
    if len(q) < 12 or len(q) > 450:
        return False
    return not (META_QUERY_RE.search(q) or has_container_phrase(q))


def is_english_prose(text: str | None, *, max_non_latin_frac: float = 0.15) -> bool:
    """Lightweight script & Latin-ratio check ensuring blueprints and `<think>` stay in English."""
    if not text or not text.strip():
        return False
    alphas = [ch for ch in text if ch.isalpha()]
    if not alphas:
        return False
    non_en = len(_NON_EN_PROSE_SCRIPT_RE.findall(text))
    if non_en / len(alphas) > max_non_latin_frac:
        return False
    non_latin = sum(1 for ch in alphas if ord(ch) > 0x024F and not (0x0370 <= ord(ch) <= 0x03FF))
    return (non_latin / len(alphas)) <= 0.20


def check_blueprint_guard(instruction: str | None) -> bool:
    """Zero-LLM anti-spoiler & container hygiene check on a Stage-1 `self_instruction` blueprint."""
    if not instruction:
        return False
    ins = instruction.strip()
    words = ins.split()
    if len(words) < 10 or len(words) > 120:
        return False
    if not is_english_prose(ins):
        return False
    if has_container_phrase(ins):
        return False
    if "\\boxed" in ins or "<answer>" in ins or "```" in ins:
        return False
    return not (_SOLVED_EQUATION_RE.search(ins) or _SPOILER_ANSWER_CUE_RE.search(ins))


def sanitize_json_escapes(s: str) -> str:
    """Double lone non-JSON backslashes so LaTeX macros survive `json.JSONDecoder`."""
    return _JSON_ESCAPE_FIX.sub(
        lambda m: m.group(0) if m.group(1) is not None else r"\\",
        s,
    )


def parse_open_string(completion: str) -> str | None:
    """Parse a completion continuing an open JSON string (`"field": "<COMPLETION>`)."""
    try:
        value, _end = json.JSONDecoder().raw_decode('"' + sanitize_json_escapes(completion))
    except json.JSONDecodeError:
        return None
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value or None


def parse_grounding_and_instruction(completion: str) -> tuple[str | None, str | None]:
    """Parse single-line completion continuing after `"grounding_mode": "`."""
    raw = '{"grounding_mode": "' + sanitize_json_escapes(completion)
    dec = json.JSONDecoder()
    obj: Any = None
    try:
        obj, _end = dec.raw_decode(raw)
    except json.JSONDecodeError:
        trimmed = raw.rstrip()
        if trimmed.endswith('"') and not trimmed.endswith('\\"'):
            try:
                obj, _end = dec.raw_decode(trimmed + "}")
            except json.JSONDecodeError:
                return None, None
        else:
            return None, None
    if not isinstance(obj, dict):
        return None, None
    mode = obj.get("grounding_mode")
    ins = obj.get("self_instruction")
    if mode not in GROUNDING_LABELS or not isinstance(ins, str) or not ins.strip():
        return None, None
    return str(mode), " ".join(ins.split())


def platt_prob(logit_diff: float, *, temperature: float = 0.61659, bias: float = 1.45392) -> float:
    """Convert `logprob(" Yes") - logprob(" No")` to calibrated `p_hard_ok`."""
    z = max(-40.0, min(40.0, (float(logit_diff) + bias) / max(temperature, 1e-6)))
    return 1.0 / (1.0 + math.exp(-z))


def split_think_and_body(
    raw_text: str, *, prefilled_think: bool = True
) -> tuple[str, str] | None:
    """Split completion into `(think_trace, final_body)`."""
    if not raw_text:
        return None
    txt = raw_text.strip()
    if txt.startswith("<think>"):
        txt = txt[len("<think>") :].lstrip()
    elif not prefilled_think:
        return None

    close_idx = txt.find("</think>")
    if close_idx < 0:
        return None
    trace = txt[:close_idx].strip()
    body = txt[close_idx + len("</think>") :].strip()
    body = re.sub(r"<\|im_end\|>\s*$", "", body).strip()
    if not trace or not body:
        return None
    return trace, body


def format_think_and_body(trace: str, body: str, *, include_open_tag: bool = True) -> str:
    """Canonical serialization of `(trace, body)`."""
    prefix = "<think>\n" if include_open_tag else ""
    return f"{prefix}{trace.strip()}\n</think>\n\n{body.strip()}"


def audit_steno_trace(
    trace: str,
    *,
    query_result: str = "positive",
    require_entropy: bool = True,
    min_families: int = 3,
) -> StenoAudit:
    """Audit stenographic marker coverage, English-only invariant, and epistemic alignment."""
    if not trace or len(trace.strip()) < 16:
        return StenoAudit(
            valid_structure=False,
            english_ok=False,
            has_logical=False,
            has_conclusion=False,
            has_epistemic=False,
            has_certain_marker=False,
            has_uncertain_marker=False,
            epistemic_aligned=False,
            has_verification=False,
            has_tree=False,
            entropy_values=(),
            family_count=0,
            steno_score=0.0,
            hard_steno_ok=False,
        )

    en_ok = is_english_prose(trace)
    has_logical = any(m in trace for m in LOGICAL_MARKERS)
    has_conclusion = "∴" in trace
    has_certain = any(m in trace for m in EPISTEMIC_CERTAIN_MARKERS)
    has_uncertain = any(m in trace for m in EPISTEMIC_UNCERTAIN_MARKERS)
    has_epistemic = has_certain or has_uncertain
    has_verification = any(m in trace for m in VERIFICATION_MARKERS)
    has_tree = any(m in trace for m in TREE_MARKERS)
    ent_vals = tuple(float(m.group(1)) for m in ENTROPY_TAG_RE.finditer(trace))
    has_entropy = len(ent_vals) >= 1

    if query_result in ("negative", "ambiguous", "absurd"):
        epistemic_aligned = has_uncertain
    else:
        epistemic_aligned = has_epistemic

    families = sum([has_logical, has_epistemic, has_verification, has_tree])
    score_parts = [
        0.20 if has_logical else 0.0,
        0.15 if has_conclusion else 0.0,
        0.20 if epistemic_aligned else (0.10 if has_epistemic else 0.0),
        0.15 if has_verification else 0.0,
        0.15 if has_tree else 0.0,
        0.15 if has_entropy else 0.0,
    ]
    steno_score = round(sum(score_parts), 4)
    hard_ok = bool(
        en_ok
        and families >= min_families
        and has_conclusion
        and epistemic_aligned
        and (has_entropy or not require_entropy)
    )
    return StenoAudit(
        valid_structure=True,
        english_ok=en_ok,
        has_logical=has_logical,
        has_conclusion=has_conclusion,
        has_epistemic=has_epistemic,
        has_certain_marker=has_certain,
        has_uncertain_marker=has_uncertain,
        epistemic_aligned=epistemic_aligned,
        has_verification=has_verification,
        has_tree=has_tree,
        entropy_values=ent_vals,
        family_count=families,
        steno_score=steno_score,
        hard_steno_ok=hard_ok,
    )


def token_shannon_entropy_from_logprobs(
    logprob_entry: Mapping[Any, Any] | None,
    *,
    max_nats: float = 3.0,
) -> float:
    """Compute renormalized top-K token Shannon entropy (in nats) from one vLLM logprob dict."""
    if not logprob_entry:
        return 0.0
    lps: list[float] = []
    for val in logprob_entry.values():
        lp = getattr(val, "logprob", val)
        try:
            f_lp = float(lp)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f_lp):
            lps.append(f_lp)
    if len(lps) <= 1:
        return 0.0
    m = max(lps)
    weights = [math.exp(lp - m) for lp in lps]
    z = sum(weights)
    if z <= 0.0:
        return 0.0
    ent = -sum((w / z) * math.log(max(w / z, 1e-12)) for w in weights)
    return max(0.0, min(max_nats, ent))


def extract_vllm_token_spans_and_entropies(
    vllm_output: Any,
    tokenizer: Any | None = None,
) -> tuple[list[tuple[int, int]], list[float]]:
    """Extract character `(start, end)` spans and per-token Shannon entropies from `CompletionOutput`."""
    logprobs = getattr(vllm_output, "logprobs", None) or []
    token_ids = getattr(vllm_output, "token_ids", None) or []
    full_text: str = getattr(vllm_output, "text", "") or ""
    if not logprobs:
        return [], []

    pieces: list[str] = []
    entropies: list[float] = []
    for idx, lp_dict in enumerate(logprobs):
        entropies.append(token_shannon_entropy_from_logprobs(lp_dict))
        tok_id = token_ids[idx] if idx < len(token_ids) else None
        piece = ""
        if lp_dict and tok_id is not None and tok_id in lp_dict:
            dec = getattr(lp_dict[tok_id], "decoded_token", None)
            if isinstance(dec, str):
                piece = dec
        if not piece and tokenizer is not None and tok_id is not None:
            piece = tokenizer.decode([int(tok_id)], skip_special_tokens=False)
        pieces.append(piece)

    spans: list[tuple[int, int]] = []
    cursor = 0
    for piece in pieces:
        if not piece:
            spans.append((cursor, cursor))
            continue
        pos = full_text.find(piece, cursor)
        if pos >= 0 and pos - cursor <= 8:
            spans.append((pos, pos + len(piece)))
            cursor = pos + len(piece)
        else:
            end = min(len(full_text), cursor + len(piece))
            spans.append((cursor, end))
            cursor = end
    return spans, entropies


def _window_entropy_at_char(
    char_pos: int,
    spans: Sequence[tuple[int, int]],
    entropies: Sequence[float],
    *,
    window_tokens: int = 5,
) -> float:
    if not spans or not entropies:
        return 0.0
    start_tok = 0
    for i, (_s, e) in enumerate(spans):
        if e > char_pos:
            start_tok = i
            break
    else:
        start_tok = max(0, len(spans) - 1)
    window = [
        float(entropies[j])
        for j in range(start_tok, min(len(entropies), start_tok + max(1, window_tokens)))
    ]
    if not window:
        return 0.0
    top = sorted(window, reverse=True)[:2]
    return round(sum(top) / len(top), 1)


def calibrate_trace_entropy(
    raw_completion: str,
    spans: Sequence[tuple[int, int]],
    entropies: Sequence[float],
    *,
    prefilled_think: bool = True,
    min_tags: int = 2,
    inject_threshold: float = 0.35,
) -> tuple[str, dict[str, float]]:
    """Calibrate `⟨H≈X.X⟩` tags inside `<think>` from empirical vLLM top-K token Shannon entropies."""
    split = split_think_and_body(raw_completion, prefilled_think=prefilled_think)
    if split is None or not spans or not entropies:
        mean_h = round(sum(entropies) / len(entropies), 4) if entropies else 0.0
        return raw_completion, {"mean_token_H": mean_h, "mean_tag_H": 0.0, "n_calibrated_tags": 0.0}

    trace, body = split
    trace_offset = max(raw_completion.find(trace), 0)
    calibrated_vals: list[float] = []

    def _replace_tag(m: re.Match[str]) -> str:
        abs_end = trace_offset + m.end()
        h = _window_entropy_at_char(abs_end, spans, entropies, window_tokens=5)
        calibrated_vals.append(h)
        return f"⟨H≈{h:.1f}⟩"

    new_trace = ENTROPY_TAG_RE.sub(_replace_tag, trace)
    existing_count = len(ENTROPY_TAG_RE.findall(new_trace))
    if existing_count < min_tags:
        candidates: list[tuple[float, int, int]] = []
        for idx, line in enumerate(new_trace.splitlines(keepends=True)):
            if ENTROPY_TAG_RE.search(line):
                continue
            m = BRANCH_ANCHOR_RE.search(line)
            if not m:
                continue
            snippet = line.strip()[:24]
            orig_pos = raw_completion.find(snippet, trace_offset) if snippet else -1
            probe_pos = (orig_pos + m.end()) if orig_pos >= 0 else trace_offset
            h = _window_entropy_at_char(probe_pos, spans, entropies, window_tokens=5)
            candidates.append((h, idx, m.end()))

        needed = min_tags - existing_count
        ranked = sorted(candidates, key=lambda x: (-x[0], x[1]))
        chosen_lines: dict[int, tuple[int, float]] = {}
        for rank_i, (h, line_idx, anchor_end) in enumerate(ranked):
            if rank_i < needed or (
                h >= inject_threshold and existing_count + len(chosen_lines) < 4
            ):
                chosen_lines[line_idx] = (anchor_end, h)

        if chosen_lines:
            lines = new_trace.splitlines(keepends=True)
            for line_idx, (anchor_end, h) in chosen_lines.items():
                ln = lines[line_idx]
                lines[line_idx] = f"{ln[:anchor_end]} ⟨H≈{h:.1f}⟩{ln[anchor_end:]}"
                calibrated_vals.append(h)
            new_trace = "".join(lines)

    trace_end = trace_offset + len(trace)
    trace_tok_entropies = [
        float(h) for (s, e), h in zip(spans, entropies) if e > trace_offset and s < trace_end
    ]
    mean_trace_h = (
        round(sum(trace_tok_entropies) / len(trace_tok_entropies), 4)
        if trace_tok_entropies
        else 0.0
    )
    include_open = raw_completion.lstrip().startswith("<think>")
    rebuilt = format_think_and_body(new_trace, body, include_open_tag=include_open)
    return rebuilt, {
        "mean_token_H": mean_trace_h,
        "mean_tag_H": (
            round(sum(calibrated_vals) / len(calibrated_vals), 4) if calibrated_vals else 0.0
        ),
        "n_calibrated_tags": float(len(calibrated_vals)),
    }


def _instruction_ngram_vec(text: str | None) -> dict[str, float]:
    if not text:
        return {}
    norm = " ".join(text.lower().split())
    counts: dict[str, float] = defaultdict(float)
    words = _WORD_RE.findall(norm)
    for w in words:
        counts[f"w:{w}"] += 1.0
    for a, b in itertools.pairwise(words):
        counts[f"b:{a}_{b}"] += 1.0
    compact = norm[:240]
    for i in range(max(len(compact) - 3, 0)):
        counts[f"c:{compact[i : i + 4]}"] += 0.35
    sq = sum(v * v for v in counts.values())
    if sq <= 1e-12:
        return {}
    inv = 1.0 / math.sqrt(sq)
    return {k: v * inv for k, v in counts.items()}


def select_dpp_subset(
    candidates: Sequence[tuple[str | None, str | None, float]],
    k: int,
    *,
    mode_weight: float = 0.35,
) -> list[int]:
    """Cholesky Greedy MAP k-DPP subset selector over `(grounding_mode, instruction, quality)`."""
    n = len(candidates)
    if k <= 0:
        return []
    if n <= k:
        return list(range(n))

    mw = max(0.0, min(1.0, float(mode_weight)))
    vecs = [_instruction_ngram_vec(ins) for _, ins, _ in candidates]
    quals = [max(float(q), 1e-4) for _, _, q in candidates]
    modes = [m for m, _, _ in candidates]

    L: list[list[float]] = [[0.0] * n for _ in range(n)]
    for i in range(n):
        L[i][i] = quals[i] * quals[i]
        vi = vecs[i]
        for j in range(i + 1, n):
            vj = vecs[j]
            if not vi or not vj:
                cos = 0.0
            elif len(vi) <= len(vj):
                cos = sum(v * vj.get(feat, 0.0) for feat, v in vi.items())
            else:
                cos = sum(v * vi.get(feat, 0.0) for feat, v in vj.items())
            same_mode = 1.0 if (modes[i] is not None and modes[i] == modes[j]) else 0.0
            k_ij = mw * same_mode + (1.0 - mw) * cos
            val = quals[i] * k_ij * quals[j]
            L[i][j] = val
            L[j][i] = val

    cis: list[list[float]] = [[0.0] * k for _ in range(n)]
    di2: list[float] = [L[i][i] for i in range(n)]
    selected: list[int] = []
    chosen = [False] * n

    for step_idx in range(k):
        best_i = -1
        best_val = -1.0
        for i in range(n):
            if not chosen[i] and di2[i] > best_val:
                best_val = di2[i]
                best_i = i
        if best_i < 0 or best_val <= 1e-12:
            rem = [i for i in range(n) if not chosen[i]]
            rem.sort(key=lambda idx: (-quals[idx], idx))
            for idx in rem[: k - len(selected)]:
                chosen[idx] = True
                selected.append(idx)
            break
        chosen[best_i] = True
        selected.append(best_i)
        eis_denom = math.sqrt(best_val)
        for i in range(n):
            if chosen[i]:
                continue
            dot = sum(cis[best_i][t] * cis[i][t] for t in range(step_idx))
            ei = (L[best_i][i] - dot) / eis_denom
            cis[i][step_idx] = ei
            di2[i] = max(0.0, di2[i] - ei * ei)

    return selected
