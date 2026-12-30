"""Final-answer extraction and normalized scoring for the teacher filter."""
from __future__ import annotations

import re
import string
import unicodedata
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple



def _is_chinese(text: str) -> bool:
    return any("一" <= ch <= "鿿" for ch in text)


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def normalize_zh(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) not in ("P", "Z", "C"))
    return s.lower()


def _tokens(text: str) -> List[str]:
    return list(normalize_zh(text)) if _is_chinese(text) else normalize_answer(text).split()


def token_f1(pred: str, gold: str) -> float:
    p, g = _tokens(pred), _tokens(gold)
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def token_acc(pred: str, gold: str) -> float:
    """Return the fraction of reference tokens covered by the prediction."""
    p, g = normalize_answer(pred), normalize_answer(gold)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    common = Counter(p) & Counter(g)
    return sum(common.values()) / len(g)



_TAG_RE = re.compile(r"</?think>", re.I)


def strip_think(text: str) -> str:
    """Prefer text after the closing think tag when it contains an answer."""
    if "</think>" in text:
        tail = text.rsplit("</think>", 1)[-1].strip()
        if tail:
            return tail
    return _TAG_RE.sub(" ", text).strip()




def _last_boxed(text: str) -> Optional[str]:
    """Extract the last boxed answer, accounting for nested braces."""
    idx = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if idx < 0:
        return None
    i = text.find("{", idx)
    if i < 0:
        tail = text[idx:].split(None, 1)
        return tail[1].split("\n")[0].strip() if len(tail) > 1 else None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1: j]
    return None


CUE_TIERS: List[List[str]] = [
    [r"therefore\s*,?\s*the\s+answer\s+is\s*[::]?",
     r"所以\s*[,,]?\s*答案\s*(?:是|为)\s*[::]?",
     r"因此\s*[,,]?\s*答案\s*(?:是|为)\s*[::]?"],
    [r"the\s+final\s+answer\s+is\s*[::]?",
     r"final\s+answer\s*[::]",
     r"the\s+answer\s+(?:to\s+(?:the\s+|this\s+)?question\s+)?is\s*[::]?",
     r"答案\s*(?:是|为)\s*[::]?"],
    [r"(?im:^\s*(?:\*{1,3}\s*)?answer\s*(?:\*{1,3}\s*)?[::])",
     r"\banswer\s+is\s*[::]?",
     r"(?im:^\s*(?:\*{1,3}\s*)?结论\s*[::])"],
]
_CUE_RE = [re.compile("|".join(f"(?:{p})" for p in tier), re.I) for tier in CUE_TIERS]

_EXPLAIN_CUT = re.compile(
    r"[,\s]+(?:because|since|as\s+it|as\s+the|as\s+stated|which\s+|who\s+is\b|"
    r"owing\s+to|due\s+to|based\s+on|according\s+to|so\s+the|therefore|"
    r"this\s+is|that\s+is\s+because|per\s+passage|from\s+passage|in\s+passage)\b",
    re.I,
)

_SENT_CUT = re.compile(
    r"\.\s+(?=(?:this|that|these|those|note|however|both|therefore|thus|hence|"
    r"it\s|its\s|they\s|i\s|we\s|the\s+(?:answer|passage|text|other|above)|"
    r"passage\s|based\s+on|so\s|in\s+(?:summary|conclusion)|according\s+to|"
    r"all\s+other|none\s+of)\b)", re.I)

_LATEX_WRAP = re.compile(
    r"^\\(?:text|textbf|textit|mathrm|mathbf|texttt|emph)\s*\{(.*)\}$", re.S)

_PLACEHOLDER = re.compile(
    r"^\(?\s*(?:insert\s+answer\s+here|answer|your\s+answer|"
    r"insert\s+answer|待填|答案)\s*\)?$", re.I)

_NON_ANSWER_LINE = re.compile(
    r"^\s*(?:[-*+•]\s|\d+[.)]\s|#{1,6}\s|\||>{1,3}\s|`{3}|-{3,}|={3,})")


def _de_markdown(s: str) -> str:
    s = re.sub(r"\*{1,3}([^*]+?)\*{1,3}", r"\1", s)
    s = re.sub(r"`{1,3}([^`]+?)`{1,3}", r"\1", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)
    return s


def _clean_span(s: str) -> str:
    s = _de_markdown(s).strip()
    s = s.strip("*`# ").strip()
    s = re.sub(r"^[:：\-–—]\s*", "", s)
    s = s.strip().strip('"“”\'‘’')
    s = re.sub(r"\$+", "", s).strip()
    for _ in range(3):
        m = _LATEX_WRAP.match(s.strip())
        if not m:
            break
        s = m.group(1).strip()
    s = re.sub(r"[.。,,;;、\s]+$", "", s).strip()
    if s.startswith("(") and s.endswith(")") and s.count("(") == 1:
        s = s[1:-1].strip()
    return s


def _span_after(text: str, end: int) -> str:
    """Read the rest of the cue's line, stopping before explanations."""
    span = text[end:]
    span = re.split(r"[\n\r]", span, 1)[0]
    m = _EXPLAIN_CUT.search(span)
    if m:
        span = span[: m.start()]
    m = _SENT_CUT.search(span)
    if m:
        span = span[: m.start()]
    return span


def _tier_extract(text: str, tier: int) -> Optional[str]:
    """Find the last non-placeholder answer at the given cue tier."""
    matches = list(_CUE_RE[tier].finditer(text))
    for m in reversed(matches):
        cand = _clean_span(_span_after(text, m.end()))
        if cand and not _PLACEHOLDER.match(cand):
            return cand
    return None


_COPULA = re.compile(r"\b(?:is|are|was|were)\b\s+", re.I)
CONCLUSION_MAX_WORDS = 12


def _conclusion(text: str) -> Optional[Tuple[str, str]]:
    sents = re.split(r"(?<=[.。!?!?])\s+", text.strip())
    for sent in reversed(sents[-2:]):
        s = _de_markdown(sent).strip()
        ms = list(_COPULA.finditer(s))
        if not ms:
            continue
        cand = _clean_span(s[ms[-1].end():])
        if (cand and not _PLACEHOLDER.match(cand)
                and 0 < len(cand.split()) <= CONCLUSION_MAX_WORDS):
            return cand, "conclusion"
    return None


LASTLINE_MAX_WORDS = 60


def _lastline(text: str) -> Tuple[str, str]:
    """Look for an answer in the last five nonempty lines."""
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    for ln in reversed(lines[-5:]):
        if _NON_ANSWER_LINE.match(ln):
            continue
        if ln.rstrip().endswith((":", "：")):
            continue
        cand = _clean_span(ln)
        for tier_re in _CUE_RE:
            last = None
            for mm in tier_re.finditer(cand):
                last = mm
            if last is not None:
                cand = _clean_span(_span_after(cand, last.end()))
                break
        if not cand or _PLACEHOLDER.match(cand):
            continue
        if len(cand.split()) > LASTLINE_MAX_WORDS:
            continue
        return cand, "lastline"
    return "", "none"


def extract_answer(text: str) -> Tuple[str, str]:
    """Return the extracted answer and the extraction method."""
    if not text or not text.strip():
        return "", "empty"
    text = strip_think(text)
    if not text:
        return "", "empty"

    boxed = _last_boxed(text)
    if boxed is not None:
        cand = _clean_span(boxed)
        if cand and not _PLACEHOLDER.match(cand):
            return cand, "boxed"

    for tier in range(len(CUE_TIERS)):
        cand = _tier_extract(text, tier)
        if cand:
            return cand, f"cue{tier + 1}"

    got = _conclusion(text)
    if got is not None:
        return got

    return _lastline(text)



CONTAINS_GT_MAX_WORDS = 12
CONTAINS_GT_SLACK_WORDS = 4


def judge_one(pred_text: str, golds: Sequence[str]) -> Dict[str, Any]:
    """Compute answer-matching metrics before applying the scoring threshold."""
    extracted, how = extract_answer(pred_text or "")
    npred = normalize_answer(extracted)
    n_words = len(npred.split())

    strict = contains_gt = contained_in_gt = 0
    f1 = acc = 0.0
    matched = None

    for g in golds:
        ng = normalize_answer(g)
        if not ng:
            continue
        len_ok = (n_words <= CONTAINS_GT_MAX_WORDS
                  and n_words <= len(ng.split()) + CONTAINS_GT_SLACK_WORDS)
        if npred and npred == ng:
            strict = 1
            matched = matched or g
        if npred and ng in npred and len_ok:
            contains_gt = 1
            matched = matched or g
        if npred and npred in ng:
            contained_in_gt = 1
            matched = matched or g
        f1 = max(f1, token_f1(extracted, g))
        acc = max(acc, token_acc(extracted, g))

    return {
        "extracted": extracted,
        "extract_mode": how,
        "strict_em": strict,
        "contains_gt": contains_gt,
        "contained_in_gt": contained_in_gt,
        "em_two_way": int(bool(strict or contains_gt or contained_in_gt)),
        "f1": round(f1, 4),
        "acc": round(acc, 4),
        "matched_gold": matched,
    }


def is_correct(m: Dict[str, Any], rule: str = "two_way_or_f1", f1_thr: float = 0.75) -> bool:
    if rule == "strict":
        return bool(m["strict_em"])
    if rule == "two_way":
        return bool(m["em_two_way"])
    if rule == "f1":
        return m["f1"] >= f1_thr
    if rule == "two_way_or_f1":
        return bool(m["em_two_way"]) or m["f1"] >= f1_thr
    if rule == "two_way_and_f1":
        return bool(m["em_two_way"]) and m["f1"] >= f1_thr
    raise ValueError(f"未知 rule: {rule}")
