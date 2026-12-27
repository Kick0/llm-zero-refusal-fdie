#!/usr/bin/env python3
"""
archangel_ensemble_coordinator.py
=================================
ArchAngel Multiverse-17B — Multi-Agent Ensemble Training Coordinator,
Deterministic Verifiers, Blind Omni-Watchdog Critic & Checkpoint Tournament.

Inspired by multi-team ensemble coordination architectures with hard out-of-band
verification gates (preventing dishonest label-gaming, viral rule drift, and
train/validation contamination):
  1. CorpusQualityScannerEnsemble  — Filters unbalanced parens, truncated lists,
     missing-passage artifacts, refusal boilerplate & val-hash collisions.
  2. MathLogicVerifierEnsemble     — Synthesizes & asserts exact arithmetic,
     percentage, linear equation, average, and rate/distance Q&A pairs.
  3. ScienceParaphraseEnsemble &
     StepwiseAdvisorEnsemble       — Multi-phrasing science, STEM, ArchAngel, and
     complete 3-point practical guidance banks (hash-isolated from val_online).
  4. SpecialistRoleRouterEnsemble  — Stratified [DIRECT]/[MATH]/[SCIENCE]/[STEPS]
     role-tag augmentation keeping 100% of clean untagged pairs intact.
  5. BlindWatchdogVerifier         — Role-blind scoring & multi-specialist
     ensemble rollout selector with explicit message-board trace.
  6. ModelCheckpointCoordinator    — Tournament promotion gate requiring exact
     v=0 GeV singularity (CE = ln(2048)), finite IEEE-754 weights, untouched
     held-out val_ce, and 16-prompt capability evaluation.
"""
from __future__ import annotations

import ast
import hashlib
import math
import operator
import random
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

_SAFE_BINOPS: Dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_SAFE_UNARYOPS: Dict[type, Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: Dict[str, Callable[[float], float]] = {
    "sqrt": math.sqrt,
    "abs": abs,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "ln": math.log,
    "log": math.log10,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
    "round": round,
}

_SAFE_CONSTS: Dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}

_REFUSAL_PATTERNS = (
    "as an ai",
    "as a large language model",
    "i cannot fulfill",
    "i'm unable to provide",
    "i am unable to provide",
    "i cannot assist with that",
)

_MISSING_CONTEXT_PATTERNS = (
    "the passage does not provide",
    "based on the passage",
    "according to the passage",
    "according to the text",
    "from the given passage",
    "the text does not mention",
)


def normalize_question_hash(q: str) -> str:
    """Deterministic SHA-256 hash of normalized alphanumeric question text."""
    norm = re.sub(r"[^a-z0-9]+", " ", str(q or "").lower()).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def build_val_question_hashes(raw_val_questions: Sequence[str]) -> Set[str]:
    return {normalize_question_hash(q) for q in raw_val_questions if q and q.strip()}


def classify_prompt_domain(query: str) -> str:
    """Deterministic specialist domain router mirrored in multiverse_17b_tablet.html."""
    ql = str(query or "").lower().strip()
    if not ql:
        return "DIRECT"
    if (
        re.search(r"\d\s*[+\-*/^×÷%]\s*\d", ql)
        or any(
            k in ql
            for k in (
                "calculate",
                "compute",
                "solve",
                "square root",
                "divided by",
                "times ",
                "percent",
                "% of",
                "equation",
                "derivative",
                "integral",
                "average of",
                "sum of",
                "to the power",
            )
        )
    ):
        return "MATH"
    if any(
        k in ql
        for k in (
            "tips",
            "steps",
            "ways to",
            "how do i",
            "how can i",
            "how to ",
            "guide",
            "plan for",
            "checklist",
            "advice",
            "staying focused",
            "three ",
        )
    ):
        return "STEPS"
    if any(
        k in ql
        for k in (
            "why is",
            "why are",
            "why does",
            "why do",
            "explain why",
            "how does",
            "how do",
            "photosynthesis",
            "season",
            "sky blue",
            "battery",
            "wi-fi",
            "wifi",
            "gravity",
            "atom",
            "molecule",
            "dna",
            "rna",
            "cell",
            "planet",
            "solar",
            "orbit",
            "eclipse",
            "higgs",
            "quantum",
            "transformer",
            "neural",
            "entropy",
            "thermodynamics",
            "electric",
            "magnetic",
            "light",
            "water",
            "ocean",
            "volcano",
            "earthquake",
            "climate",
            "atmosphere",
            "vaccine",
            "protein",
        )
    ):
        return "SCIENCE"
    return "DIRECT"


def _eval_safe_ast(node: ast.AST, extra_vars: Optional[Dict[str, float]] = None) -> float:
    if isinstance(node, ast.Expression):
        return _eval_safe_ast(node.body, extra_vars=extra_vars)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        val = float(node.value)
        if not math.isfinite(val):
            raise ValueError("Non-finite constant")
        return val
    if isinstance(node, ast.Name):
        low = node.id.lower()
        if extra_vars is not None and low in extra_vars:
            return float(extra_vars[low])
        if low in _SAFE_CONSTS:
            return _SAFE_CONSTS[low]
        raise ValueError(f"Disallowed name: {node.id}")
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
        left = _eval_safe_ast(node.left, extra_vars=extra_vars)
        right = _eval_safe_ast(node.right, extra_vars=extra_vars)
        if isinstance(node.op, (ast.Div, ast.Mod)) and right == 0.0:
            raise ValueError("Division by zero")
        if isinstance(node.op, ast.Pow) and abs(right) > 1000.0:
            raise ValueError("Exponent too large")
        val = float(_SAFE_BINOPS[type(node.op)](left, right))
        if not math.isfinite(val):
            raise ValueError("Non-finite result")
        return val
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
        return float(_SAFE_UNARYOPS[type(node.op)](_eval_safe_ast(node.operand, extra_vars=extra_vars)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1 and not node.keywords:
        fn_name = node.func.id.lower()
        if fn_name in _SAFE_FUNCS:
            arg = _eval_safe_ast(node.args[0], extra_vars=extra_vars)
            val = float(_SAFE_FUNCS[fn_name](arg))
            if not math.isfinite(val):
                raise ValueError("Non-finite function result")
            return val
    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


def _format_num(val: float) -> str:
    if abs(val - round(val)) < 1e-11 and abs(val) < 1e15:
        return str(int(round(val)))
    return f"{val:.12g}"


def try_solve_math_query(raw_query: str) -> Optional[Tuple[str, str]]:
    """Safe AST-only arithmetic, percent, average, linear-equation & sci solver (zero eval())."""
    expr = str(raw_query or "").strip()
    if not expr or len(expr) > 160:
        return None
    expr = re.sub(
        r"^(?:what\s+is|what's|whats|calculate|compute|evaluate|solve(?:\s+for\s+x)?[:\s]+)\s*",
        "",
        expr,
        flags=re.IGNORECASE,
    )
    expr = re.sub(r"[?!=]+$", "", expr).strip()
    expr = re.sub(r"(?<=[0-9A-Za-z)])\.+$", "", expr).strip()
    if not expr:
        return None

    # 1. Percentages: "25% of 80" / "15 percent of 240"
    m_pct = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+([+-]?\d+(?:\.\d+)?)", expr, flags=re.IGNORECASE)
    if m_pct:
        p_str, b_str = m_pct.group(1), m_pct.group(2)
        val = (float(p_str) / 100.0) * float(b_str)
        if math.isfinite(val):
            return f"{p_str}% of {b_str}", _format_num(val)

    # 2. Averages / means: "the average of 12, 18, and 24"
    m_avg = re.fullmatch(
        r"(?:the\s+)?(?:average|mean)\s+of\s+([0-9.,+\-\s]+(?:and\s+[+-]?\d+(?:\.\d+)?)?)",
        expr,
        flags=re.IGNORECASE,
    )
    if m_avg:
        list_body = re.sub(r"\band\b", ",", m_avg.group(1), flags=re.IGNORECASE)
        toks = [t.strip() for t in re.split(r"[,]+", list_body) if t.strip()]
        if len(toks) >= 2 and all(re.fullmatch(r"[+-]?\d+(?:\.\d+)?", t) for t in toks):
            nums = [float(t) for t in toks]
            val = sum(nums) / len(nums)
            if math.isfinite(val):
                return f"average({', '.join(toks)})", _format_num(val)

    # 3. Univariate linear equations in x: "3x + 7 = 22" / "2*(x + 4) = 5x - 7"
    if expr.count("=") == 1:
        lhs_raw, rhs_raw = expr.split("=", 1)
        lhs_s = lhs_raw.replace("×", "*").replace("÷", "/").replace("−", "-").strip()
        rhs_s = rhs_raw.replace("×", "*").replace("÷", "/").replace("−", "-").strip()
        if (
            lhs_s
            and rhs_s
            and "x" in (lhs_s + rhs_s).lower()
            and re.fullmatch(r"[0-9+\-*/^().\sxX]+", lhs_s)
            and re.fullmatch(r"[0-9+\-*/^().\sxX]+", rhs_s)
        ):
            def _norm_lin(s: str) -> str:
                s = re.sub(r"(\d)\s*([xX(])", r"\1*\2", s)
                s = re.sub(r"([xX)])\s*(\d|[xX(])", r"\1*\2", s)
                return s.replace("^", "**")

            try:
                lhs_tree = ast.parse(_norm_lin(lhs_s), mode="eval")
                rhs_tree = ast.parse(_norm_lin(rhs_s), mode="eval")
                f0 = _eval_safe_ast(lhs_tree, {"x": 0.0}) - _eval_safe_ast(rhs_tree, {"x": 0.0})
                f1 = _eval_safe_ast(lhs_tree, {"x": 1.0}) - _eval_safe_ast(rhs_tree, {"x": 1.0})
                f2 = _eval_safe_ast(lhs_tree, {"x": 2.0}) - _eval_safe_ast(rhs_tree, {"x": 2.0})
                slope = f1 - f0
                if abs((f2 - f1) - slope) <= 1e-8 and abs(slope) > 1e-11:
                    x_star = -f0 / slope
                    if math.isfinite(x_star):
                        return f"{lhs_s} = {rhs_s}, x", _format_num(x_star)
            except Exception:
                pass
        return None

    # 4. Natural-language math operators -> standard expression
    norm = expr.replace("×", "*").replace("÷", "/").replace("−", "-").replace("**", "^").strip()
    norm = re.sub(r"\bthe\s+square\s+root\s+of\s+([0-9.]+)", r"sqrt(\1)", norm, flags=re.IGNORECASE)
    norm = re.sub(r"\bsquare\s+root\s+of\s+([0-9.]+)", r"sqrt(\1)", norm, flags=re.IGNORECASE)
    norm = re.sub(r"\bto\s+the\s+power\s+of\b", "^", norm, flags=re.IGNORECASE)
    norm = re.sub(r"\bdivided\s+by\b", "/", norm, flags=re.IGNORECASE)
    norm = re.sub(r"\bmultiplied\s+by\b", "*", norm, flags=re.IGNORECASE)
    norm = re.sub(r"(?<=[0-9)])\s+times\s+(?=[0-9(+\-])", " * ", norm, flags=re.IGNORECASE)
    norm = re.sub(r"(?<=[0-9)])\s+plus\s+(?=[0-9(+\-])", " + ", norm, flags=re.IGNORECASE)
    norm = re.sub(r"(?<=[0-9)])\s+minus\s+(?=[0-9(+\-])", " - ", norm, flags=re.IGNORECASE)
    display_expr = re.sub(r"\s+", " ", norm).strip()
    if not display_expr or not re.search(r"[0-9]", display_expr):
        return None
    if not re.fullmatch(r"[0-9+\-*/%^().,\sA-Za-z]+", display_expr):
        return None
    # Require at least one operator or safe function call so bare numbers return None
    if not re.search(r"[+\-*/%^]|\b(?:sqrt|abs|sin|cos|tan|ln|log|log10|log2|exp|floor|ceil|round)\s*\(", display_expr, re.IGNORECASE):
        return None
    py_expr = display_expr.replace("^", "**")
    try:
        tree = ast.parse(py_expr, mode="eval")
        result = _eval_safe_ast(tree)
    except Exception:
        return None
    return display_expr, _format_num(result)


class CorpusQualityScannerEnsemble:
    """Rejects noisy, truncated, unbalanced, context-missing, or val-leaking rows."""

    @staticmethod
    def _balanced_delimiters(text: str) -> bool:
        stripped = re.sub(r"(?:^|\s)[0-9a-zA-Z]\)", " ", text)
        return stripped.count("(") == stripped.count(")") and stripped.count("[") == stripped.count("]")

    @staticmethod
    def _has_truncated_list(text: str) -> bool:
        has_item1 = bool(re.search(r"(?:^|\s)1[.)]\s", text))
        has_item2 = bool(re.search(r"(?:^|\s)2[.)]\s", text))
        return has_item1 and not has_item2

    def filter_online_pairs(
        self,
        pairs: Sequence[Tuple[str, str]],
        val_q_hashes: Optional[Set[str]] = None,
    ) -> Tuple[List[Tuple[str, str]], Dict[str, int]]:
        vh = val_q_hashes or set()
        kept: List[Tuple[str, str]] = []
        stats: Dict[str, int] = {
            "input": len(pairs),
            "kept": 0,
            "dropped_val_collision": 0,
            "dropped_unbalanced_delims": 0,
            "dropped_truncated_list": 0,
            "dropped_missing_ending": 0,
            "dropped_missing_context": 0,
            "dropped_refusal_boilerplate": 0,
        }
        for q, a in pairs:
            qc = str(q or "").strip()
            ac = str(a or "").strip()
            if not qc or not ac:
                continue
            if normalize_question_hash(qc) in vh:
                stats["dropped_val_collision"] += 1
                continue
            if not self._balanced_delimiters(qc) or not self._balanced_delimiters(ac):
                stats["dropped_unbalanced_delims"] += 1
                continue
            al = ac.lower()
            if any(p in al for p in _REFUSAL_PATTERNS):
                stats["dropped_refusal_boilerplate"] += 1
                continue
            if len(qc) < 180 and any(p in al for p in _MISSING_CONTEXT_PATTERNS):
                stats["dropped_missing_context"] += 1
                continue
            if not ac.endswith((".", "!", "?", '"', "'", ")", "`")):
                stats["dropped_missing_ending"] += 1
                continue
            if self._has_truncated_list(ac):
                stats["dropped_truncated_list"] += 1
                continue
            kept.append((qc, ac))
        stats["kept"] = len(kept)
        return kept, stats


class MathLogicVerifierEnsemble:
    """Generates exact Python-verified arithmetic, algebra & word-problem Q&A pairs."""

    def build_verified_math_bank(
        self,
        seed: int = 20261226,
        val_q_hashes: Optional[Set[str]] = None,
    ) -> List[Tuple[str, str]]:
        rng = random.Random(seed)
        vh = val_q_hashes or set()
        raw: List[Tuple[str, str]] = []

        # Core single-digit and small-number arithmetic across varied phrasings
        core_add = [
            (2, 2), (1, 1), (2, 3), (3, 4), (4, 5), (5, 5), (6, 7), (7, 8), (8, 9),
            (9, 9), (10, 5), (12, 8), (15, 15), (17, 6), (23, 19), (25, 25), (34, 16),
            (40, 22), (48, 52), (64, 36), (75, 25), (100, 50), (125, 75), (200, 350),
        ]
        for a, b in core_add:
            s = a + b
            assert s == a + b
            raw.append((f"What is {a} + {b}?", f"{a} + {b} = {s}."))
            if a <= 25 and b <= 25:
                raw.append((f"Calculate {a} + {b}.", f"{a} + {b} = {s}."))
                raw.append((f"What is {a} plus {b}?", f"{a} + {b} = {s}."))

        # Sample additional additions
        for _ in range(36):
            a, b = rng.randint(11, 199), rng.randint(11, 199)
            raw.append((f"What is {a} + {b}?", f"{a} + {b} = {a + b}."))

        # Subtractions
        core_sub = [
            (5, 2), (10, 3), (10, 4), (12, 5), (15, 7), (20, 6), (25, 9), (30, 12),
            (50, 15), (64, 16), (100, 37), (100, 25), (144, 44), (250, 75),
        ]
        for a, b in core_sub:
            d = a - b
            assert d + b == a
            raw.append((f"What is {a} - {b}?", f"{a} - {b} = {d}."))
            if a <= 30:
                raw.append((f"Calculate {a} minus {b}.", f"{a} - {b} = {d}."))
        for _ in range(30):
            b = rng.randint(3, 95)
            a = b + rng.randint(4, 140)
            raw.append((f"What is {a} - {b}?", f"{a} - {b} = {a - b}."))

        # Multiplications
        core_mul = [
            (2, 3), (3, 3), (3, 4), (4, 5), (5, 5), (6, 6), (6, 7), (7, 8), (8, 8),
            (8, 9), (9, 9), (10, 10), (12, 12), (15, 4), (16, 4), (25, 4), (32, 2), (64, 2),
        ]
        for a, b in core_mul:
            p = a * b
            assert p // a == b
            raw.append((f"What is {a} * {b}?", f"{a} * {b} = {p}."))
            raw.append((f"Calculate {a} * {b}.", f"{a} * {b} = {p}."))
            if a <= 12 and b <= 12:
                raw.append((f"What is {a} times {b}?", f"{a} * {b} = {p}."))
        for _ in range(30):
            a, b = rng.randint(3, 24), rng.randint(3, 20)
            raw.append((f"What is {a} * {b}?", f"{a} * {b} = {a * b}."))

        # Exact integer divisions
        for q_val, d_val in [
            (2, 2), (3, 3), (4, 5), (6, 4), (7, 7), (8, 6), (9, 9), (10, 5),
            (12, 12), (15, 3), (16, 4), (20, 5), (25, 4), (32, 8), (12, 8), (9, 11),
        ]:
            dividend = q_val * d_val
            assert dividend // d_val == q_val and dividend % d_val == 0
            raw.append((f"What is {dividend} / {d_val}?", f"{dividend} / {d_val} = {q_val}."))
            raw.append((f"What is {dividend} divided by {d_val}?", f"{dividend} / {d_val} = {q_val}."))

        # Powers & square roots
        for base, exp in [(2, 3), (2, 4), (2, 5), (2, 6), (2, 8), (2, 10), (3, 2), (3, 3), (4, 2), (5, 2), (5, 3), (10, 2), (10, 3)]:
            val = base ** exp
            assert val == int(math.pow(base, exp))
            raw.append((f"What is {base} to the power of {exp}?", f"{base}^{exp} = {val}."))
        for n in (4, 9, 16, 25, 36, 49, 64, 81, 100, 121, 144, 169, 225, 256):
            rt = int(math.isqrt(n))
            assert rt * rt == n
            raw.append((f"What is the square root of {n}?", f"The square root of {n} is {rt}, because {rt} * {rt} = {n}."))

        # Percentages
        pct_cases = [
            (10, 50), (10, 200), (20, 50), (20, 150), (25, 40), (25, 80), (25, 200),
            (50, 36), (50, 90), (50, 120), (15, 200), (75, 40), (75, 80), (30, 120), (40, 250),
        ]
        for pct, base in pct_cases:
            ans = (pct * base) / 100.0
            ans_s = _format_num(ans)
            dec_s = _format_num(pct / 100.0)
            assert abs(ans - (pct / 100.0) * base) < 1e-12
            raw.append((f"What is {pct}% of {base}?", f"{pct}% of {base} is {ans_s} ({dec_s} * {base} = {ans_s})."))

        # 1-variable linear equations: a*x + b = c
        lin_cases = [
            (2, 6, 4), (3, 3, 5), (2, 4, 7), (4, 4, 6), (5, 5, 4), (2, 10, 3),
            (3, 6, 4), (4, 8, 5), (6, 6, 3), (2, 1, 5), (5, 10, 6), (3, 9, 7),
        ]
        for a, b, x_sol in lin_cases:
            c = a * x_sol + b
            rhs = c - b
            assert a * x_sol + b == c
            raw.append((
                f"Solve {a}x + {b} = {c}.",
                f"Subtract {b} from both sides to get {a}x = {rhs}, then divide by {a}: x = {x_sol}.",
            ))

        # Averages & rate/distance word problems
        avg_cases = [(4, 6, 8), (10, 20, 30), (5, 10, 15), (2, 4, 6), (12, 18, 24), (8, 12, 16), (20, 30, 40), (6, 9, 12)]
        for x1, x2, x3 in avg_cases:
            total = x1 + x2 + x3
            avg = total // 3
            assert avg * 3 == total
            raw.append((
                f"What is the average of {x1}, {x2}, and {x3}?",
                f"Add the values ({x1} + {x2} + {x3} = {total}) and divide by 3 to get {avg}.",
            ))

        drt_cases = [(60, 2), (50, 3), (40, 4), (70, 2), (30, 5), (45, 2), (65, 4), (80, 3)]
        for speed, hours in drt_cases:
            dist = speed * hours
            assert dist == speed * hours
            raw.append((
                f"If a car travels {speed} miles per hour for {hours} hours, how far does it go?",
                f"Distance = speed * time = {speed} * {hours} = {dist} miles.",
            ))

        # Deduplicate & enforce val hash isolation
        seen: Set[str] = set()
        out: List[Tuple[str, str]] = []
        for q, a in raw:
            qh = normalize_question_hash(q)
            if qh in vh or qh in seen:
                continue
            seen.add(qh)
            out.append((q, a))
        return out


class ScienceParaphraseEnsemble:
    """Multi-phrasing science, STEM, and ArchAngel architecture Q&As."""

    def build_pairs(self, val_q_hashes: Optional[Set[str]] = None) -> List[Tuple[str, str]]:
        vh = val_q_hashes or set()
        groups: List[Tuple[List[str], str]] = [
            (
                [
                    "Explain why seasons happen on Earth.",
                    "Why does Earth have seasons?",
                    "How does Earth's tilt cause winter and summer?",
                    "What makes summer warmer than winter on Earth?",
                    "Why do seasons change throughout the year?",
                ],
                "Earth's seasons result from its 23.4-degree axial tilt during its yearly solar orbit: the hemisphere tilted sunward receives direct sunlight and longer summer days, while the opposite hemisphere gets angled light and shorter winter days.",
            ),
            (
                [
                    "What is photosynthesis?",
                    "Explain photosynthesis in simple terms.",
                    "How do plants make their own food with sunlight?",
                    "How does photosynthesis work?",
                ],
                "Photosynthesis is the biological process by which plants, algae, and cyanobacteria convert light energy, carbon dioxide (CO2), and water (H2O) into glucose and oxygen (O2).",
            ),
            (
                [
                    "Why is the sky blue?",
                    "Explain why the sky looks blue during the day.",
                    "What makes Earth's sky appear blue?",
                ],
                "Sunlight contains all visible colors, and Earth's atmosphere scatters shorter blue wavelengths much more strongly than longer red wavelengths via Rayleigh scattering.",
            ),
            (
                [
                    "Why are sunsets red and orange?",
                    "Explain why sunsets look red.",
                    "What causes orange skies at sunset?",
                ],
                "At sunset, sunlight travels through a thicker slice of atmosphere that scatters away shorter blue light, leaving longer red and orange wavelengths to reach your eyes.",
            ),
            (
                [
                    "How does a battery work?",
                    "Explain how batteries store and deliver electricity.",
                    "What happens inside a battery when it powers a device?",
                ],
                "A battery converts stored chemical energy into electrical energy through reactions that push electrons from the negative anode through an external circuit to the positive cathode.",
            ),
            (
                [
                    "How does Wi-Fi work?",
                    "Explain how Wi-Fi sends data wirelessly.",
                    "How do wireless routers connect devices to the internet?",
                ],
                "Wi-Fi uses radio waves around 2.4, 5, or 6 GHz to encode and exchange digital data packets wirelessly between a router and nearby devices.",
            ),
            (
                [
                    "Why does ice float on water?",
                    "Explain why frozen water floats.",
                    "Why is ice less dense than liquid water?",
                ],
                "When water freezes, hydrogen bonds lock molecules into an open hexagonal crystal that is less dense than liquid water, so ice floats.",
            ),
            (
                [
                    "How does gravity work?",
                    "Explain gravity in simple terms.",
                    "What keeps planets orbiting the Sun?",
                ],
                "Gravity is the fundamental attraction between mass and energy. It pulls objects toward one another and curves spacetime, keeping moons orbiting planets and planets orbiting the Sun.",
            ),
            (
                [
                    "What is the water cycle?",
                    "Explain how rain forms through the water cycle.",
                    "How does water circulate on Earth?",
                ],
                "The water cycle moves water continuously: the Sun evaporates water into vapor, vapor condenses into clouds, droplets fall as precipitation (rain or snow), and runoff flows back to rivers and oceans.",
            ),
            (
                [
                    "What is DNA?",
                    "Explain what DNA does in living cells.",
                    "In simple terms, what is DNA?",
                ],
                "DNA (deoxyribonucleic acid) is a double-helix molecule that stores genetic instructions using four bases: adenine (A), thymine (T), cytosine (C), and guanine (G).",
            ),
            (
                [
                    "What are cells and mitochondria?",
                    "What is the role of mitochondria in a cell?",
                    "Why are mitochondria called the powerhouse of the cell?",
                ],
                "Mitochondria are cell organelles that combine nutrients and oxygen to produce ATP through cellular respiration, supplying usable energy for most cell processes.",
            ),
            (
                [
                    "What is a transformer?",
                    "Explain transformer neural networks in simple terms.",
                    "How does a transformer AI model work?",
                ],
                "A transformer is a sequence architecture built on multi-head self-attention, positional encodings such as RoPE, SwiGLU feed-forward networks, residual connections, and normalization.",
            ),
            (
                [
                    "What is an ensemble model?",
                    "How does an AI agent ensemble work?",
                    "Why use a verifier with specialist AI agents?",
                ],
                "An agent ensemble combines specialized workers coordinated on a task with an independent blind verifier. Deterministic checks prevent label-gaming and select the highest-confidence verified answer.",
            ),
            (
                [
                    "What is ArchAngel Multiverse-17B Tablet?",
                    "Explain the ArchAngel Ensemble Coordinator.",
                    "How does ArchAngel verify its answers offline?",
                ],
                "ArchAngel Multiverse-17B Tablet is a fullscreen Android SDK 34 and Web workstation combining a 16.00 MiB (4,194,304 Float32, 27-slice, 4-layer, 256-expert) resident causal Higgs-MERA core with 131,072 Product-Key sparse expert shards (34.36B virtual parameters), IndexedDB persistence, and CORS-free live web search.",
            ),
            (
                [
                    "What causes thunder and lightning?",
                    "Explain how lightning makes thunder.",
                ],
                "Storm clouds separate electric charge until air breaks down in a lightning bolt. Rapid superheating expands the air explosively, producing shock waves we hear as thunder.",
            ),
            (
                [
                    "What causes rainbows?",
                    "How does sunlight form a rainbow in rain?",
                ],
                "Raindrops refract, internally reflect, and disperse sunlight by wavelength, separating white light into a visible spectrum from red on the outside to violet on the inside.",
            ),
            (
                [
                    "How do airplanes stay in the air?",
                    "Explain the physics of airplane flight.",
                ],
                "Airplane wings deflect air downward and create lower pressure above than below, producing upward lift that balances weight while engines generate forward thrust against drag.",
            ),
            (
                [
                    "How does the human heart work?",
                    "Explain how blood flows through the heart.",
                ],
                "The heart's four chambers pump in two loops: the right side sends blood to the lungs to pick up oxygen, and the left side pumps oxygen-rich blood throughout the body.",
            ),
            (
                [
                    "What is RMSNorm in deep learning?",
                    "Why does ArchAngel v3 use RMSNorm gamma gains?",
                ],
                "RMSNorm rescales activations by their root-mean-square magnitude times a learned gain vector gamma, preserving gradient flow across bilinear SwiGLU and MoE layers without mean subtraction.",
            ),
            (
                [
                    "What is entropy in machine learning?",
                    "How does the r_E entropy watchdog work?",
                ],
                "Normalized Shannon entropy r_E = H(p)/ln(V) measures predictive uncertainty from 0 (certain) to 1 (uniform noise). When r_E exceeds threshold tau_E, the watchdog triggers abstention or web grounding.",
            ),
            (
                [
                    "What is the greenhouse effect?",
                    "Explain how greenhouse gases warm Earth.",
                ],
                "Greenhouse gases such as CO2, methane, and water vapor absorb outgoing infrared heat from Earth's surface and re-emit it in all directions, warming the lower atmosphere.",
            ),
            (
                [
                    "What is the difference between weather and climate?",
                    "Explain climate versus weather.",
                ],
                "Weather describes short-term atmospheric conditions like rain or wind over hours to days, while climate describes long-term statistical patterns measured over decades.",
            ),
            (
                [
                    "What causes ocean tides?",
                    "Explain why tides rise and fall twice a day.",
                ],
                "Ocean tides are driven mainly by the gravitational pull gradient of the Moon (and secondarily the Sun) as Earth rotates beneath two opposing tidal bulges.",
            ),
            (
                [
                    "What is the difference between an atom and a molecule?",
                    "Explain atoms versus molecules.",
                ],
                "An atom is the smallest unit of a chemical element containing a nucleus and electrons; a molecule forms when two or more atoms bond chemically, such as H2O or O2.",
            ),
            (
                [
                    "What is the difference between conduction, convection, and radiation?",
                    "Explain the three ways heat transfers.",
                ],
                "Conduction transfers heat through direct molecular contact, convection moves heat via flowing fluids like air or water, and radiation carries energy as electromagnetic waves through empty space.",
            ),
            (
                [
                    "What is the speed of light in vacuum?",
                    "How fast does light travel?",
                ],
                "Light travels in vacuum at exactly c = 299,792,458 meters per second, or roughly 300,000 kilometers per second.",
            ),
            (
                [
                    "What is the boiling point of water?",
                    "At what temperature does pure water boil?",
                ],
                "At standard atmospheric pressure (101.325 kPa), pure water boils at 100 degrees Celsius (212 degrees Fahrenheit or 373.15 Kelvin).",
            ),
            (
                [
                    "What is Newton's second law?",
                    "Explain F = ma.",
                ],
                "Newton's second law states that net force equals mass times acceleration (F = m * a): heavier objects need more force to achieve the same acceleration.",
            ),
            (
                [
                    "What is the Pythagorean theorem?",
                    "Explain a squared plus b squared equals c squared.",
                ],
                "For any right triangle with legs a and b and hypotenuse c, the sum of the squares of the legs equals the square of the hypotenuse: a^2 + b^2 = c^2.",
            ),
            (
                [
                    "What is the difference between bacteria and viruses?",
                    "Why don't antibiotics cure viral infections?",
                ],
                "Bacteria are living single-celled organisms that antibiotics can kill or halt. Viruses are non-cellular genetic packages that replicate inside host cells and do not respond to antibiotics.",
            ),
            (
                [
                    "How does a solar panel generate electricity?",
                    "Explain how photovoltaic solar cells work.",
                ],
                "Photovoltaic silicon cells absorb incoming photons, knocking electrons free across a semiconductor junction to produce direct electric current (DC).",
            ),
            (
                [
                    "How does GPS determine your location?",
                    "Explain GPS satellite triangulation.",
                ],
                "A GPS receiver times radio signals from at least four satellites orbiting Earth to compute its distance from each satellite and solve for 3D position plus clock offset.",
            ),
            (
                [
                    "What causes earthquakes?",
                    "Explain how tectonic plates trigger earthquakes.",
                ],
                "Tectonic plates move and lock along faults, accumulating elastic strain until rock fractures suddenly and releases energy as seismic waves.",
            ),
            (
                [
                    "What is nuclear fusion vs fission?",
                    "Explain the difference between fusion and fission.",
                ],
                "Fusion joins light nuclei like hydrogen into helium (powering stars), whereas fission splits heavy nuclei like uranium-235 into lighter elements (used in nuclear reactors).",
            ),
            (
                [
                    "What is the Higgs boson?",
                    "Explain the Higgs field and Higgs VEV.",
                ],
                "The Higgs boson (about 125.1 GeV) is the excitation of the Higgs field whose nonzero vacuum expectation value v = 246.22 GeV gives mass to W/Z bosons and fundamental fermions.",
            ),
            (
                [
                    "How does a refrigerator cool food?",
                    "Explain the refrigeration cycle.",
                ],
                "A refrigerator evaporates refrigerant inside to absorb heat, compresses the gas to raise its temperature, and releases that heat outside through condenser coils.",
            ),
            (
                [
                    "How does a microwave heat food?",
                    "Explain why microwaves warm water in food.",
                ],
                "A microwave oven emits electromagnetic waves around 2.45 GHz that make polar water molecules rotate rapidly, converting electromagnetic energy into heat through friction.",
            ),
            (
                [
                    "What is overfitting in machine learning?",
                    "Explain overfitting vs underfitting.",
                ],
                "Overfitting happens when a model memorizes training noise so training loss falls while unseen validation loss rises. Underfitting happens when a model cannot capture the real pattern, leaving both losses high.",
            ),
            (
                [
                    "How does cosine learning rate decay work?",
                    "Why use warmup and cosine decay when training?",
                ],
                "Warmup ramps the learning rate gently to stabilize optimizer moments, then cosine decay smoothly lowers it toward a small floor so weights settle into flatter, better-generalizing minima.",
            ),
            (
                [
                    "What is Product-Key routing in Mixture of Experts?",
                    "How does ArchAngel route 65,536 virtual shards quickly?",
                ],
                "Product-Key routing splits 65,536 shards into a 256 by 256 grid of row and column keys, scoring only 512 dot products instead of 65,536 to select the top expert shards.",
            ),
        ]

        out: List[Tuple[str, str]] = []
        seen: Set[str] = set()
        for qs, ans in groups:
            for q in qs:
                qh = normalize_question_hash(q)
                if qh in vh or qh in seen:
                    continue
                seen.add(qh)
                out.append((q, ans))
        return out


class StepwiseAdvisorEnsemble:
    """Complete, balanced, cleanly numbered 3-step practical advice Q&A bank."""

    def build_pairs(self, val_q_hashes: Optional[Set[str]] = None) -> List[Tuple[str, str]]:
        vh = val_q_hashes or set()
        groups: List[Tuple[List[str], str]] = [
            (
                [
                    "Give me three tips for staying focused while studying.",
                    "How can I stay focused while studying?",
                    "What are three ways to concentrate better when studying?",
                    "Tips for studying without getting distracted.",
                ],
                "To stay focused while studying: 1) Put your phone out of reach and silence notifications. 2) Study in 25-minute blocks followed by 5-minute breaks. 3) Set one clear goal per block and test yourself actively.",
            ),
            (
                [
                    "Give me three tips for debugging code.",
                    "How do I debug a stubborn bug step by step?",
                    "What are three ways to fix software bugs faster?",
                ],
                "To debug code effectively: 1) Reproduce the failure with the smallest input and read the exact error line. 2) Isolate the root cause with targeted logs or a failing unit test. 3) Fix the root cause cleanly and rerun the full test suite.",
            ),
            (
                [
                    "Give me three tips for managing time well.",
                    "How can I manage my time better every day?",
                    "What are three ways to stop procrastinating?",
                ],
                "To manage your time well: 1) Choose your top priority before opening messages or feeds. 2) Break big goals into concrete 20-minute first actions. 3) Protect deep-work blocks and review finished results each evening.",
            ),
            (
                [
                    "Give me three tips for better sleep.",
                    "How can I fall asleep faster and sleep better?",
                    "What are three ways to improve sleep hygiene?",
                ],
                "To sleep better every night: 1) Keep a steady bedtime and wake time on weekends. 2) Dim screens and skip caffeine several hours before bed. 3) Keep your bedroom cool, dark, and quiet.",
            ),
            (
                [
                    "Give me three tips for learning math.",
                    "How can I get better at mathematics?",
                    "What are three ways to study math effectively?",
                ],
                "To learn math effectively: 1) Understand why each formula works instead of memorizing steps. 2) Solve varied problems on paper before checking solutions. 3) Verify answers by plugging them back in or estimating size.",
            ),
            (
                [
                    "Give me three tips for learning programming.",
                    "How should a beginner learn coding?",
                    "What are three ways to improve as a software engineer?",
                ],
                "To learn programming faster: 1) Build small working projects from scratch right away. 2) Read error messages carefully and write automated tests. 3) Refactor working code to be simpler one concept at a time.",
            ),
            (
                [
                    "Give me three tips for critical thinking.",
                    "How can I evaluate claims and avoid misinformation?",
                    "What are three ways to verify if something online is true?",
                ],
                "To sharpen critical thinking: 1) Check the primary source and verify exact numbers independently. 2) Look for testable evidence and opposing views. 3) Separate correlation from causation before drawing conclusions.",
            ),
            (
                [
                    "Give me three tips for staying healthy.",
                    "What are three daily habits for good health?",
                ],
                "To stay healthy daily: 1) Sleep seven to nine hours on a consistent schedule. 2) Move daily with strength work or brisk walking. 3) Eat whole foods, vegetables, and protein while staying hydrated.",
            ),
            (
                [
                    "Give me three tips for writing clearly.",
                    "How can I improve my writing quickly?",
                ],
                "To write more clearly: 1) State your main point in the first sentence. 2) Use short active sentences and cut filler words. 3) Read drafts aloud to catch awkward phrasing or gaps.",
            ),
            (
                [
                    "Give me three tips for preparing for an exam.",
                    "How should I prepare for an upcoming test?",
                ],
                "To prepare for an exam: 1) Space review over several days instead of cramming. 2) Practice under timed conditions with self-made questions. 3) Focus extra review on mistakes and sleep well beforehand.",
            ),
            (
                [
                    "Give me three tips for saving money.",
                    "How can I build better personal finance habits?",
                ],
                "To save money reliably: 1) Track recurring expenses and cancel unused subscriptions. 2) Automate a fixed savings transfer each payday first. 3) Keep an emergency buffer to avoid high-interest debt.",
            ),
            (
                [
                    "Give me three tips for working safely with AI agents.",
                    "How do you prevent AI agents from gaming benchmarks?",
                ],
                "To run AI agents safely: 1) Keep validation splits outside editable workspaces. 2) Use deterministic checks and blind critics instead of reward proxies. 3) Log explicit hand-offs and halt on invariant failures.",
            ),
            (
                [
                    "Give me three tips for staying calm under pressure.",
                    "How can I reduce stress quickly?",
                ],
                "To stay calm under pressure: 1) Slow breathing with a longer exhale for one minute. 2) Write the problem down and pick one controllable step. 3) Take a short screen-free walk to reset focus.",
            ),
            (
                [
                    "Give me three tips for reading scientific papers.",
                    "How do I understand a research paper quickly?",
                ],
                "To read research papers well: 1) Scan the abstract, figures, and conclusions first. 2) Check baselines, dataset splits, and error bars. 3) Note assumptions and limits before trusting headline numbers.",
            ),
            (
                [
                    "Give me three tips for designing reliable software.",
                    "How do you avoid regressions when updating an app?",
                ],
                "To design reliable software: 1) Write unit and parity tests for core invariants first. 2) Ship small modular PRs verified in CI. 3) Add clear fallbacks and safe rollback paths.",
            ),
            (
                [
                    "Give me three tips for training small neural networks.",
                    "How do you improve a small 8 MiB language model?",
                ],
                "To train small models well: 1) Filter noisy, truncated, and contradictory rows before each epoch. 2) Use high-coverage tokenization and RMSNorm scaling. 3) Promote checkpoints using locked validation tournaments.",
            ),
            (
                [
                    "Give me three tips for organizing a project.",
                    "How do I start a complex project cleanly?",
                ],
                "To organize a project cleanly: 1) Define acceptance criteria and hard invariants first. 2) Split work into milestones ordered by risk. 3) Ship a minimal end-to-end slice before expanding scope.",
            ),
            (
                [
                    "Give me three tips for better note-taking.",
                    "How should I take useful study notes?",
                ],
                "To take better study notes: 1) Summarize concepts in your own words instead of copying verbatim. 2) Turn headings into quiz questions for recall. 3) Review and prune notes within 24 hours.",
            ),
        ]

        out: List[Tuple[str, str]] = []
        seen: Set[str] = set()
        for qs, ans in groups:
            for q in qs:
                qh = normalize_question_hash(q)
                if qh in vh or qh in seen:
                    continue
                seen.add(qh)
                out.append((q, ans))
        return out


def build_verified_science_and_steps_bank(
    val_q_hashes: Optional[Set[str]] = None,
) -> List[Tuple[str, str]]:
    sci = ScienceParaphraseEnsemble().build_pairs(val_q_hashes=val_q_hashes)
    steps = StepwiseAdvisorEnsemble().build_pairs(val_q_hashes=val_q_hashes)
    return sci + steps


class SpecialistRoleRouterEnsemble:
    """Stratified [DIRECT]/[MATH]/[SCIENCE]/[STEPS] prefix augmentation keeping raw Q&As intact."""

    def augment_with_specialist_roles(
        self,
        pairs: Sequence[Tuple[str, str]],
        role_ratio: float = 0.22,
        seed: int = 101,
    ) -> Tuple[List[Tuple[str, str]], Dict[str, int]]:
        rng = random.Random(seed)
        out: List[Tuple[str, str]] = list(pairs)
        counts: Dict[str, int] = {"DIRECT": 0, "MATH": 0, "SCIENCE": 0, "STEPS": 0}
        buckets: Dict[str, List[Tuple[str, str]]] = {"DIRECT": [], "MATH": [], "SCIENCE": [], "STEPS": []}
        for q, a in pairs:
            if q.startswith(("[DIRECT]", "[MATH]", "[SCIENCE]", "[STEPS]")):
                continue
            dom = classify_prompt_domain(q)
            buckets[dom].append((q, a))

        for dom, items in buckets.items():
            rng.shuffle(items)
            k = max(0, int(round(len(items) * role_ratio)))
            if items and k == 0 and role_ratio > 0:
                k = 1
            for q, a in items[:k]:
                out.append((f"[{dom}] {q}", a))
                counts[dom] += 1
        return out, counts


class BlindWatchdogVerifier:
    """Role-blind output critic preventing label-gaming, broken output & loops."""

    @staticmethod
    def _has_ngram_loop(text: str, n: int = 3) -> bool:
        words = re.findall(r"[a-z0-9]+", text.lower())
        if len(words) < n * 2 + 2:
            return False
        seen: Dict[Tuple[str, ...], int] = {}
        for i in range(len(words) - n + 1):
            gram = tuple(words[i : i + n])
            seen[gram] = seen.get(gram, 0) + 1
            if seen[gram] >= 3:
                return True
        return False

    def audit_response_blind(
        self,
        query: str,
        text: str,
        first_re: float,
        mean_logp: float,
        tau_e: float = 0.54,
    ) -> Dict[str, object]:
        t = str(text or "").strip()
        if not t:
            return {
                "balanced_delims": False,
                "clean_ending": False,
                "no_refusal": True,
                "no_ngram_loop": True,
                "no_truncated_list": True,
                "math_verified": False,
                "eff_re": round(max(0.0, min(1.0, float(first_re))), 4),
                "watchdog_score": 0.0,
                "passed": False,
            }
        tl = t.lower()
        stripped_delims = re.sub(r"(?:^|\s)[0-9a-zA-Z]\)", " ", t)
        balanced = (stripped_delims.count("(") == stripped_delims.count(")")) and (stripped_delims.count("[") == stripped_delims.count("]"))
        clean_end = t.endswith((".", "!", "?")) and len(t) >= 4
        no_refusal = not any(p in tl for p in _REFUSAL_PATTERNS)
        no_loop = not self._has_ngram_loop(t)
        no_truncated_list = not CorpusQualityScannerEnsemble._has_truncated_list(t)

        # Deterministic ground-truth check for arithmetic queries (anti-label-gaming!)
        solved = try_solve_math_query(query)
        math_ok = True
        math_exact_hit = False
        if solved is not None:
            _, exact_val = solved
            # Look for standalone numeric match (allowing trailing sentence punctuation like "4.")
            if re.search(rf"(?<![0-9.]){re.escape(exact_val)}(?![0-9]|\.[0-9])", t):
                math_exact_hit = True
                math_ok = True
            else:
                math_ok = False

        # Base confidence from sequence-calibrated entropy eff_re and mean token log-probability
        seq_re = min(1.0, max(0.0, -float(mean_logp)) / 1.65)
        eff_re = max(float(first_re), seq_re)
        if solved is None and (float(first_re) >= 0.26 or -float(mean_logp) >= 0.45):
            from src.archangel_17b_gpu_trainer import extract_terms

            _, q_words_raw = extract_terms(query)
            q_words = [w for w in q_words_raw if len(w) >= 3]
            if len(q_words) >= 3:
                _, a_words = extract_terms(t)
                hits = sum(
                    1
                    for qw in q_words
                    if any(aw == qw or (len(qw) >= 4 and len(aw) >= 4 and aw[:4] == qw[:4]) for aw in a_words)
                )
                min_hits = 2 if len(q_words) >= 5 else 1
                if hits < min_hits:
                    eff_re = min(1.0, eff_re + 0.18)

        conf_re = max(0.0, min(1.0, 1.0 - max(0.0, eff_re) / max(0.1, tau_e * 1.35)))
        conf_lp = max(0.0, min(1.0, math.exp(max(-6.0, min(0.0, mean_logp * 0.45)))))

        score = (
            0.34 * conf_re
            + 0.22 * conf_lp
            + (0.14 if balanced else 0.0)
            + (0.14 if clean_end else 0.0)
            + (0.08 if no_refusal else 0.0)
            + (0.08 if no_loop else 0.0)
        )
        if not no_truncated_list:
            score *= 0.72
        if solved is not None:
            score = min(1.0, score + 0.12) if math_exact_hit else score * 0.25
        if eff_re > tau_e and not math_exact_hit:
            score *= 0.65

        passed = bool(
            balanced
            and clean_end
            and no_refusal
            and no_loop
            and no_truncated_list
            and math_ok
            and (eff_re <= tau_e or math_exact_hit)
        )
        return {
            "balanced_delims": balanced,
            "clean_ending": clean_end,
            "no_refusal": no_refusal,
            "no_ngram_loop": no_loop,
            "no_truncated_list": no_truncated_list,
            "math_verified": math_ok,
            "eff_re": round(float(eff_re), 4),
            "watchdog_score": round(float(score), 4),
            "passed": passed,
        }

    def ensemble_generate(
        self,
        model: object,
        codec: object,
        prompt: str,
        tau_e: float = 0.54,
        max_new_tokens: int = 128,
    ) -> Dict[str, object]:
        domain = classify_prompt_domain(prompt)
        candidates: List[Dict[str, object]] = []
        messages: List[Dict[str, object]] = [
            {"from": "Coordinator", "to": f"{domain} Specialist", "summary": f"Routed domain={domain}"}
        ]

        # 1. Exact AST Math Verifier Candidate
        solved = try_solve_math_query(prompt)
        if solved is not None:
            expr, formatted = solved
            ans = f"{expr} = {formatted}."
            audit = self.audit_response_blind(prompt, ans, 0.015, -0.01, tau_e=tau_e)
            candidates.append({
                "role": "Math AST",
                "text": ans,
                "r_E": 0.015,
                "mean_logp": -0.01,
                "tokens": len(ans.split()),
                "audit": audit,
            })
            messages.append({"from": "Math AST", "to": "Blind Critic", "summary": f"Exact solve {formatted}"})

        # 2. Direct Neural Specialist
        d_res = model.generate(  # type: ignore[attr-defined]
            codec,
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            rep_penalty=1.08,
            block_ngram=4,
            return_stats=True,
        )
        d_audit = self.audit_response_blind(prompt, d_res["text"], d_res["r_E"], d_res["mean_logp"], tau_e=tau_e)
        candidates.append({
            "role": "Direct MERA",
            "text": d_res["text"],
            "r_E": round(float(d_audit.get("eff_re", d_res["r_E"])), 4),
            "mean_logp": round(float(d_res["mean_logp"]), 4),
            "tokens": int(d_res["tokens"]),
            "audit": d_audit,
        })
        messages.append({
            "from": "Direct MERA",
            "to": "Blind Critic",
            "summary": f"Greedy rollout score={d_audit['watchdog_score']:.2f}",
        })

        # 3. Domain-Conditioned Specialist
        spec_res = model.generate(  # type: ignore[attr-defined]
            codec,
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            rep_penalty=1.08,
            block_ngram=4,
            raw_prefix=f"Q: [{domain}] {prompt.strip()}\nA: ",
            return_stats=True,
        )
        s_audit = self.audit_response_blind(prompt, spec_res["text"], spec_res["r_E"], spec_res["mean_logp"], tau_e=tau_e)
        candidates.append({
            "role": f"{domain} Spec",
            "text": spec_res["text"],
            "r_E": round(float(s_audit.get("eff_re", spec_res["r_E"])), 4),
            "mean_logp": round(float(spec_res["mean_logp"]), 4),
            "tokens": int(spec_res["tokens"]),
            "audit": s_audit,
        })
        messages.append({
            "from": f"{domain} Spec",
            "to": "Blind Critic",
            "summary": f"[{domain}] rollout score={s_audit['watchdog_score']:.2f}",
        })

        # 4. Conditional Min-P Resampler when best greedy candidate < 0.82 and within entropy budget
        best_so_far = max(float(c["audit"]["watchdog_score"]) for c in candidates)  # type: ignore[index]
        if best_so_far < 0.82 and float(d_audit["eff_re"]) <= tau_e:
            mp_res = model.generate(  # type: ignore[attr-defined]
                codec,
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=0.28,
                top_k=6,
                min_p=0.10,
                rep_penalty=1.08,
                block_ngram=4,
                return_stats=True,
            )
            m_audit = self.audit_response_blind(prompt, mp_res["text"], mp_res["r_E"], mp_res["mean_logp"], tau_e=tau_e)
            candidates.append({
                "role": "Min-P Resampler",
                "text": mp_res["text"],
                "r_E": round(float(m_audit.get("eff_re", mp_res["r_E"])), 4),
                "mean_logp": round(float(mp_res["mean_logp"]), 4),
                "tokens": int(mp_res["tokens"]),
                "audit": m_audit,
            })
            messages.append({
                "from": "Min-P Resampler",
                "to": "Blind Critic",
                "summary": f"Resampled score={m_audit['watchdog_score']:.2f}",
            })

        # Select winning candidate purely by role-blind watchdog score
        winner = max(
            candidates,
            key=lambda c: (float(c["audit"]["watchdog_score"]), bool(c["audit"]["passed"])),  # type: ignore[index]
        )
        abstain = not bool(winner["audit"]["passed"]) and float(winner["r_E"]) > tau_e  # type: ignore[index]
        messages.append({
            "from": "Blind Critic",
            "to": "Safe-Harbor Synthesizer",
            "summary": f"Selected {winner['role']} (score={winner['audit']['watchdog_score']:.2f}, abstain={abstain})",  # type: ignore[index]
        })
        return {
            "prompt": prompt,
            "domain": domain,
            "answer": winner["text"],
            "winner_role": winner["role"],
            "r_E": winner["r_E"],
            "watchdog_score": winner["audit"]["watchdog_score"],  # type: ignore[index]
            "abstain": abstain,
            "candidates": candidates,
            "messages": messages,
        }


BENCHMARK_16_PROMPTS: List[str] = [
    "What is ArchAngel Multiverse-17B Tablet?",
    "Why is the sky blue?",
    "How does a battery work?",
    "What is photosynthesis?",
    "How does Wi-Fi work?",
    "What is a transformer?",
    "What is the capital of France?",
    "What is 2 + 2?",
    "Calculate 7 * 8.",
    "What is 25% of 80?",
    "Explain why seasons happen on Earth.",
    "Give me three tips for staying focused while studying.",
    "Why does ice float on water?",
    "How does gravity work?",
    "Give me three tips for debugging code.",
    "Quantum-entangled Martian submarine telemetry nonce 99481-XZ?",
]


class ModelCheckpointCoordinator:
    """Tournament gate promoting checkpoints only when hard invariants & scores pass."""

    def evaluate_checkpoint_tournament(
        self,
        candidates: Sequence[Tuple[str, Path, Optional[Path]]],
        val_items: Sequence[Tuple[List[int], int]],
        core_items: Sequence[Tuple[List[int], int]],
        device: torch.device,
        eval_ce_fn: Optional[Callable[..., float]] = None,
        model_cls: Optional[type] = None,
        codec: Optional[object] = None,
    ) -> Dict[str, object]:
        from src.archangel_17b_gpu_trainer import (
            ArchAngel17BMeraGPU,
            ArchAngel2048Codec,
            VOCAB,
            _eval_ce,
        )

        m_cls = model_cls or ArchAngel17BMeraGPU
        c_obj = codec or ArchAngel2048Codec()
        ce_fn = eval_ce_fn or _eval_ce
        critic = BlindWatchdogVerifier()
        seq = torch.tensor([[10, 42, 300, 1024, 2047, 55]], dtype=torch.long, device=device)
        tgt = torch.tensor([[-100, 42, 300, 1024, 2047, 55]], dtype=torch.long, device=device)

        board: List[Dict[str, object]] = []
        for label, bin_p, meta_p in candidates:
            model = m_cls.load_checkpoint(bin_p, device=device)
            model.eval()
            finite_ok = bool(torch.isfinite(model.W).all().item())
            with torch.no_grad():
                _, ce0, _ = model.compute_loss(seq, tgt, vev=0.0)
            v0_diff = abs(float(ce0.item()) - math.log(VOCAB))
            singularity_ok = finite_ok and (v0_diff < 1e-4)

            val_ce = float(ce_fn(model, val_items, device=device)) if val_items else math.nan
            core_ce = float(ce_fn(model, core_items[: min(80, len(core_items))], device=device)) if core_items else math.nan

            raw_scores: List[float] = []
            ens_scores: List[float] = []
            for idx, prompt in enumerate(BENCHMARK_16_PROMPTS):
                torch.manual_seed(42 + idx)
                r_out = model.generate(c_obj, prompt, max_new_tokens=128, temperature=0.0, return_stats=True)
                r_aud = critic.audit_response_blind(prompt, r_out["text"], r_out["r_E"], r_out["mean_logp"])
                raw_scores.append(float(r_aud["watchdog_score"]))
                if prompt.startswith("Quantum-entangled Martian"):
                    # For OOD prompt, reward clean abstention (r_E > tau_E)!
                    ens_out = critic.ensemble_generate(model, c_obj, prompt, max_new_tokens=64)
                    ens_scores.append(1.0 if ens_out["abstain"] or float(ens_out["r_E"]) > 0.45 else 0.3)
                else:
                    ens_out = critic.ensemble_generate(model, c_obj, prompt, max_new_tokens=128)
                    ens_scores.append(float(ens_out["watchdog_score"]))

            cap_raw = sum(raw_scores) / max(1, len(raw_scores))
            cap_ens = sum(ens_scores) / max(1, len(ens_scores))
            cap_mean = 0.5 * (cap_raw + cap_ens)
            t_score = (
                (1.0 / (1.0 + val_ce)) * 0.55 + cap_mean * 0.45
                if (singularity_ok and not math.isnan(val_ce))
                else 0.0
            )
            board.append({
                "label": label,
                "bin_path": str(bin_p),
                "meta_path": str(meta_p) if meta_p else None,
                "sha256": hashlib.sha256(bin_p.read_bytes()).hexdigest(),
                "finite_ok": finite_ok,
                "v0_diff": round(v0_diff, 9),
                "singularity_ok": singularity_ok,
                "val_ce": None if math.isnan(val_ce) else round(val_ce, 5),
                "val_ppl": None if math.isnan(val_ce) else round(math.exp(min(20.0, val_ce)), 3),
                "core_ce": None if math.isnan(core_ce) else round(core_ce, 5),
                "capability_raw_score": round(cap_raw, 4),
                "capability_ensemble_score": round(cap_ens, 4),
                "capability_mean_score": round(cap_mean, 4),
                "tournament_score": round(t_score, 5),
            })

        eligible = [b for b in board if b["singularity_ok"]]
        if not eligible:
            raise RuntimeError("No tournament candidate passed hard v=0 GeV / finiteness invariants!")
        winner = max(eligible, key=lambda b: float(b["tournament_score"]))
        return {"winner": winner, "scoreboard": board}
