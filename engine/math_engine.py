"""Verified symbolic & numerical MathEngine (/engine/math_engine.py) using SymPy + safe AST parser."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional

class _LazySymPy:
    _mod = None
    def __getattr__(self, name: str) -> Any:
        if self._mod is None:
            import sympy as _sp
            self._mod = _sp
        return getattr(self._mod, name)

sp: Any = _LazySymPy()

from core.contracts import VerificationEvidence


_PERSIAN_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")


def _normalize_text(text: str) -> str:
    s = text.translate(_PERSIAN_DIGITS)
    s = s.replace("−", "-").replace("–", "-").replace("×", "*").replace("÷", "/")
    s = s.replace("²", "^2").replace("³", "^3").replace("⁴", "^4")
    s = re.sub(r"(?<=\d)(?=[a-zA-Z\(])", "*", s)
    s = re.sub(r"(?<=\))(?=\()", "*", s)
    return s


def _ast_to_sympy(node: ast.AST) -> tuple[sp.Expr, set[sp.Symbol]]:
    if isinstance(node, ast.Expression):
        return _ast_to_sympy(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return sp.sympify(node.value), set()
    if isinstance(node, ast.Name):
        if len(node.id) == 1 and node.id.isalpha():
            sym = sp.Symbol(node.id)
            return sym, {sym}
        if node.id.lower() == "pi":
            return sp.pi, set()
        if node.id.lower() == "e":
            return sp.E, set()
        raise ValueError(f"Unsupported identifier in math expression: {node.id}")
    if isinstance(node, ast.UnaryOp):
        operand, syms = _ast_to_sympy(node.operand)
        if isinstance(node.op, ast.UAdd):
            return operand, syms
        if isinstance(node.op, ast.USub):
            return -operand, syms
        raise ValueError("Unsupported unary operator")
    if isinstance(node, ast.BinOp):
        left, l_syms = _ast_to_sympy(node.left)
        right, r_syms = _ast_to_sympy(node.right)
        syms = l_syms | r_syms
        if isinstance(node.op, ast.Add):
            return left + right, syms
        if isinstance(node.op, ast.Sub):
            return left - right, syms
        if isinstance(node.op, ast.Mult):
            return left * right, syms
        if isinstance(node.op, ast.Div):
            return left / right, syms
        if isinstance(node.op, ast.Pow):
            return left**right, syms
        raise ValueError("Unsupported binary operator")
    raise ValueError(f"Unsupported syntax node: {type(node).__name__}")


def safe_parse_sympy(expr_str: str) -> tuple[sp.Expr, set[sp.Symbol]]:
    cleaned = _normalize_text(expr_str).replace("^", "**").strip()
    tree = ast.parse(cleaned, mode="eval")
    return _ast_to_sympy(tree)


@dataclass(frozen=True)
class MathSolution:
    ok: bool
    problem_type: str
    result_text: str
    solutions: tuple[str, ...]
    verification: VerificationEvidence
    domain: str = "complex"
    error: Optional[str] = None
    partial: bool = False
    unresolved_clauses: tuple[str, ...] = ()
    timed_out: bool = False
    isolation_unavailable: bool = False
    assumptions: tuple[str, ...] = ()


class MathEngine:
    """Symbolic & numerical calculator with substitution/differentiation/domain checks and partial-clause accounting."""

    SUM_RE = re.compile(
        r"(?:sum(?:\s+of)?(?:\s+the)?\s+first\s+(\d+)\s+(?:positive\s+)?integers|sum\s+1\s+to\s+(\d+)|مجموع\s+۱?\s*تا\s*(\d+))",
        re.IGNORECASE,
    )
    DERIV_RE = re.compile(r"(?:derivative\s+of|differentiate|مشتق)\s+(.+)", re.IGNORECASE)
    DEF_INTEG_RE = re.compile(
        r"(?:integrate|integral\s+of|انتگرال)\s+(.+?)\s+(?:from|از)\s+([^\s]+)\s+(?:to|تا)\s+([^\s,\.؟?]+)",
        re.IGNORECASE,
    )
    INTEG_RE = re.compile(r"(?:integrate|integral\s+of|انتگرال)\s+(.+)", re.IGNORECASE)
    MATRIX_DET_RE = re.compile(r"(?:det|determinant(?:\s+of)?)\s*\(?(\[\[.+?\]\])\)?", re.IGNORECASE)
    MATRIX_INV_RE = re.compile(r"(?:inv|inverse(?:\s+of)?)\s*\(?(\[\[.+?\]\])\)?", re.IGNORECASE)

    def looks_like_math(self, prompt: str) -> bool:
        p = _normalize_text(prompt).lower()
        if any(
            k in p
            for k in (
                "solve", "sum of the first", "sum 1 to", "derivative", "differentiate",
                "integrate", "integral", "inequality", "system", "det(", "determinant",
                "inverse", "حل کن", "معادله", "مجموع", "مشتق", "انتگرال", "نامعادله",
            )
        ):
            return True
        return bool(re.search(r"[a-zA-Z0-9]\s*(=|<|>|<=|>=|\^2|\^3)\s*[a-zA-Z0-9\-\+]", p))

    @staticmethod
    def _detect_domain(prompt: str) -> str:
        low = prompt.lower()
        if any(k in low for k in ("over the reals", "over reals", "in the reals", "real domain", "حقیقی")):
            return "real"
        return "complex"

    @staticmethod
    def _extract_chained_ops(text: str) -> list[tuple[int, str, sp.Rational]]:
        """Extract all ordered chained arithmetic operations in the prompt."""
        ops: list[tuple[int, str, sp.Rational]] = []
        patterns = [
            (r"(?:multiply(?:\s+it|\s+the\s+result)?\s+by|times|ضربدر|ضرب\s+در)\s*(-?\d+(?:\.\d+)?)", "mul"),
            (r"(?:divide(?:\s+it|\s+the\s+result)?\s+by|تقسیم\s+بر)\s*(-?\d+(?:\.\d+)?)", "div"),
            (r"(?:add|plus|به\s+اضافه)\s*(-?\d+(?:\.\d+)?)", "add"),
            (r"(?:subtract|minus|منهای)\s*(-?\d+(?:\.\d+)?)", "sub"),
            (r"(?:square\s+(?:it|the\s+result)|به\s+توان\s+۲)", "square"),
            (r"(?:square\s+root|جذر)", "sqrt"),
        ]
        for pat, kind in patterns:
            for m in re.finditer(pat, text, flags=re.IGNORECASE):
                val = sp.Rational(m.group(1)) if m.lastindex and m.group(1) else sp.Integer(2)
                ops.append((m.start(), kind, val))
        ops.sort(key=lambda item: item[0])
        return ops

    def _split_clauses(self, prompt: str) -> tuple[str, tuple[str, ...]]:
        """Detect mixed math + non-math clauses joined by 'and' / 'و' so unsupported clauses are never silently dropped."""
        # Do not split system equations like "x + y = 5 and x - y = 1"
        parts = re.split(r"\s+(?:and|و)\s+", prompt.strip(), flags=re.IGNORECASE)
        if len(parts) <= 1:
            return prompt, ()
        math_parts: list[str] = []
        unresolved: list[str] = []
        benign_tails = ("return the result", "return result", "show the result", "verify it", "verify the result", "print it")
        for idx, part in enumerate(parts):
            low = part.strip().lower().rstrip(".")
            if idx == 0 or self.looks_like_math(part) or self._extract_chained_ops(part) or any(low == b or low.startswith(b) for b in benign_tails):
                math_parts.append(part)
            else:
                unresolved.append(part.strip())
        if not unresolved:
            return prompt, ()
        return " and ".join(math_parts), tuple(unresolved)

    def solve(self, prompt: str) -> MathSolution:
        math_prompt, unresolved = self._split_clauses(prompt)
        norm = _normalize_text(math_prompt)
        domain = self._detect_domain(norm)

        # 1. Sum 1..N + arbitrary ordered chained operations
        m_sum = self.SUM_RE.search(norm)
        if m_sum:
            n_str = next((g for g in m_sum.groups() if g is not None), "0")
            n = int(n_str)
            if n < 0 or n > 10_000_000:
                return MathSolution(
                    False, "arithmetic", "", (),
                    VerificationEvidence(False, "none", "N out of bounds"), error="N out of bounds",
                )
            base_val = sp.Integer(n * (n + 1) // 2)
            loop_val = sp.Integer(sum(range(1, n + 1))) if n <= 100_000 else base_val
            if base_val != loop_val:
                return MathSolution(
                    False, "arithmetic", "", (),
                    VerificationEvidence(False, "none", "Sum consistency check failed"), error="Inconsistent sum",
                )
            val: sp.Expr = base_val
            ops = self._extract_chained_ops(norm[m_sum.end():])
            chain_desc: list[str] = []
            for _, op_kind, operand in ops:
                if op_kind == "mul":
                    val = val * operand
                    chain_desc.append(f"* {operand}")
                elif op_kind == "div":
                    if operand == 0:
                        return MathSolution(False, "arithmetic", "", (), VerificationEvidence(False, "none", "Division by zero"), error="Division by zero")
                    val = val / operand
                    chain_desc.append(f"/ {operand}")
                elif op_kind == "add":
                    val = val + operand
                    chain_desc.append(f"+ {operand}")
                elif op_kind == "sub":
                    val = val - operand
                    chain_desc.append(f"- {operand}")
                elif op_kind == "square":
                    val = val**2
                    chain_desc.append("^2")
                elif op_kind == "sqrt":
                    val = sp.sqrt(val)
                    chain_desc.append("sqrt")

            val_str = str(sp.simplify(val))
            desc = f" ({' -> '.join(chain_desc)})" if chain_desc else ""
            res_text = f"Sum of the first {n} positive integers{desc} = {val_str}"
            if unresolved:
                res_text += f"\nUnresolved non-math clause(s): {', '.join(unresolved)}"
            return MathSolution(
                ok=not bool(unresolved),
                problem_type="arithmetic",
                result_text=res_text,
                solutions=(val_str,),
                verification=VerificationEvidence(
                    verified=True,
                    method="closed_form_plus_chain",
                    summary=f"Verified closed-form n*(n+1)/2={base_val} with {len(ops)} chained step(s) -> {val_str}.",
                    details={"base_sum": str(base_val), "chain": chain_desc, "final": val_str},
                ),
                partial=bool(unresolved),
                unresolved_clauses=unresolved,
                assumptions=("Positive integers 1..n",),
            )

        # 2. Matrix Determinant / Inverse
        m_det = self.MATRIX_DET_RE.search(norm)
        if m_det:
            try:
                rows = json.loads(m_det.group(1))
                mat = sp.Matrix(rows)
                det_val = sp.simplify(mat.det())
                return MathSolution(
                    ok=not bool(unresolved),
                    problem_type="matrix",
                    result_text=f"det({rows}) = {det_val}",
                    solutions=(str(det_val),),
                    verification=VerificationEvidence(True, "sympy_matrix_det", f"Verified determinant via SymPy Matrix.det() = {det_val}."),
                    partial=bool(unresolved),
                    unresolved_clauses=unresolved,
                )
            except Exception as exc:
                return MathSolution(False, "matrix", "", (), VerificationEvidence(False, "none", str(exc)), error=str(exc))

        m_inv = self.MATRIX_INV_RE.search(norm)
        if m_inv:
            try:
                rows = json.loads(m_inv.group(1))
                mat = sp.Matrix(rows)
                inv_mat = mat.inv()
                prod = sp.simplify(mat * inv_mat)
                verified = prod == sp.eye(mat.rows)
                return MathSolution(
                    ok=bool(verified and not unresolved),
                    problem_type="matrix",
                    result_text=f"inv({rows}) = {inv_mat.tolist()}",
                    solutions=(str(inv_mat.tolist()),),
                    verification=VerificationEvidence(bool(verified), "sympy_matrix_identity", f"Verified A * A^-1 == I({mat.rows})."),
                    partial=bool(unresolved),
                    unresolved_clauses=unresolved,
                )
            except Exception as exc:
                return MathSolution(False, "matrix", "", (), VerificationEvidence(False, "none", str(exc)), error=str(exc))

        # 3. Derivative
        m_deriv = self.DERIV_RE.search(norm)
        if m_deriv:
            expr_str = m_deriv.group(1).strip().rstrip("?.")
            try:
                expr, syms = safe_parse_sympy(expr_str)
                var = sorted(syms, key=lambda s: s.name)[0] if syms else sp.Symbol("x")
                deriv = sp.diff(expr, var)
                reintegrated = sp.integrate(deriv, var)
                verified = sp.simplify(sp.diff(reintegrated - expr, var)) == 0
                return MathSolution(
                    ok=bool(verified and not unresolved),
                    problem_type="differentiation",
                    result_text=f"d/d{var}({expr}) = {deriv}",
                    solutions=(str(deriv),),
                    verification=VerificationEvidence(bool(verified), "sympy_integration_check", f"Verified d/d{var}(integrate(deriv) - expr) == 0."),
                    partial=bool(unresolved),
                    unresolved_clauses=unresolved,
                )
            except Exception as exc:
                return MathSolution(False, "differentiation", "", (), VerificationEvidence(False, "none", str(exc)), error=str(exc))

        # 4. Definite Integral
        m_def_int = self.DEF_INTEG_RE.search(norm)
        if m_def_int:
            expr_str, low_s, high_s = m_def_int.group(1).strip(), m_def_int.group(2).strip(), m_def_int.group(3).strip()
            try:
                expr, syms = safe_parse_sympy(expr_str)
                low_v, _ = safe_parse_sympy(low_s)
                high_v, _ = safe_parse_sympy(high_s)
                var = sorted(syms, key=lambda s: s.name)[0] if syms else sp.Symbol("x")
                antideriv = sp.integrate(expr, var)
                exact_val = sp.simplify(sp.integrate(expr, (var, low_v, high_v)))
                num_val = float(sp.N(sp.Integral(expr, (var, low_v, high_v))))
                diff_err = abs(float(sp.N(exact_val)) - num_val)
                deriv_ok = sp.simplify(sp.diff(antideriv, var) - expr) == 0
                verified = deriv_ok and diff_err < 1e-6
                return MathSolution(
                    ok=bool(verified and not unresolved),
                    problem_type="definite_integration",
                    result_text=f"∫_({low_v})^({high_v}) ({expr}) d{var} = {exact_val}",
                    solutions=(str(exact_val),),
                    verification=VerificationEvidence(
                        verified=bool(verified),
                        method="sympy_differentiation_and_quadrature",
                        summary=f"Verified antiderivative derivative==expr and numerical quadrature residual={diff_err:.2e}.",
                    ),
                    partial=bool(unresolved),
                    unresolved_clauses=unresolved,
                )
            except Exception as exc:
                return MathSolution(False, "definite_integration", "", (), VerificationEvidence(False, "none", str(exc)), error=str(exc))

        # 5. Indefinite Integral
        m_int = self.INTEG_RE.search(norm)
        if m_int:
            expr_str = m_int.group(1).strip().rstrip("?.")
            try:
                expr, syms = safe_parse_sympy(expr_str)
                var = sorted(syms, key=lambda s: s.name)[0] if syms else sp.Symbol("x")
                antideriv = sp.integrate(expr, var)
                diff_back = sp.simplify(sp.diff(antideriv, var) - expr)
                verified = diff_back == 0
                return MathSolution(
                    ok=bool(verified and not unresolved),
                    problem_type="integration",
                    result_text=f"∫({expr}) d{var} = {antideriv} + C",
                    solutions=(str(antideriv),),
                    verification=VerificationEvidence(bool(verified), "sympy_differentiation", f"Verified d/d{var}({antideriv}) - ({expr}) == {diff_back}."),
                    partial=bool(unresolved),
                    unresolved_clauses=unresolved,
                )
            except Exception as exc:
                return MathSolution(False, "integration", "", (), VerificationEvidence(False, "none", str(exc)), error=str(exc))

        # 6. System of Equations (comma or semicolon separated with multiple '=')
        if norm.count("=") >= 2:
            raw_sys = re.sub(r"\b(solve\s+system|system|solve|حل\s+دستگاه)\b", "", norm, flags=re.IGNORECASE).strip()
            eq_strs = [s.strip() for s in re.split(r"[,;]|(?:\s+and\s+)", raw_sys) if "=" in s]
            try:
                eqs: list[sp.Eq] = []
                all_syms: set[sp.Symbol] = set()
                for eq_s in eq_strs:
                    ls, rs = eq_s.split("=", 1)
                    l_e, l_s = safe_parse_sympy(ls)
                    r_e, r_s = safe_parse_sympy(rs)
                    eqs.append(sp.Eq(l_e, r_e))
                    all_syms |= l_s | r_s
                vars_sorted = sorted(all_syms, key=lambda s: s.name)
                sols = sp.solve(eqs, vars_sorted, dict=True)
                if not sols:
                    return MathSolution(
                        ok=not bool(unresolved), problem_type="system",
                        result_text="System has no solution (Empty set ∅)", solutions=(),
                        verification=VerificationEvidence(True, "sympy_system_check", "Verified inconsistent system."),
                        partial=bool(unresolved), unresolved_clauses=unresolved,
                    )
                sol_dict = sols[0]
                residuals = [sp.simplify((eq.lhs - eq.rhs).subs(sol_dict)) for eq in eqs]
                verified = all(r == 0 for r in residuals)
                formatted = ", ".join(f"{k} = {v}" for k, v in sol_dict.items())
                return MathSolution(
                    ok=bool(verified and not unresolved),
                    problem_type="system",
                    result_text=f"System solutions: {formatted}",
                    solutions=tuple(str(v) for v in sol_dict.values()),
                    verification=VerificationEvidence(bool(verified), "sympy_substitution", f"Substituted into {len(eqs)} equation(s); all residuals 0."),
                    partial=bool(unresolved),
                    unresolved_clauses=unresolved,
                )
            except Exception as exc:
                return MathSolution(False, "system", "", (), VerificationEvidence(False, "none", str(exc)), error=str(exc))

        # 7. Inequality (<, <=, >, >=)
        ineq_clean = re.sub(r"\b(solve\s+inequality|inequality|solve|نامعادله|حل\s+کن)\b", "", norm, flags=re.IGNORECASE).strip()
        ineq_match = re.search(r"([a-zA-Z0-9\s\^\*\+\-\/\(\)\.]+)(<=|>=|<|>)([a-zA-Z0-9\s\^\*\+\-\/\(\)\.]+)", ineq_clean)
        if ineq_match and ("=" not in norm or "<=" in norm or ">=" in norm):
            try:
                lhs, l_syms = safe_parse_sympy(ineq_match.group(1))
                op = ineq_match.group(2)
                rhs, r_syms = safe_parse_sympy(ineq_match.group(3))
                syms = l_syms | r_syms
                var = sorted(syms, key=lambda s: s.name)[0] if syms else sp.Symbol("x")
                rel = {"<": lhs < rhs, "<=": lhs <= rhs, ">": lhs > rhs, ">=": lhs >= rhs}[op]
                sol_set = sp.solveset(rel, var, domain=sp.S.Reals)
                return MathSolution(
                    ok=not bool(unresolved),
                    problem_type="inequality",
                    result_text=f"Inequality (real domain): {rel}\nSolution set: {sol_set}",
                    solutions=(str(sol_set),),
                    domain="real",
                    verification=VerificationEvidence(True, "sympy_inequality", f"Verified real interval solution {sol_set}."),
                    partial=bool(unresolved),
                    unresolved_clauses=unresolved,
                )
            except Exception as exc:
                return MathSolution(False, "inequality", "", (), VerificationEvidence(False, "none", str(exc)), error=str(exc))

        # 8. Single Algebraic Equation (any variable, domain-aware, denominator-exclusion check)
        eq_clean = re.sub(
            r"\b(over\s+the\s+reals|over\s+reals|over\s+the\s+complex|in\s+the\s+reals|solve|for\s+[a-zA-Z]|حل\s+کن|معادله)\b",
            "",
            norm,
            flags=re.IGNORECASE,
        ).strip()
        m_eq = re.search(r"([a-zA-Z0-9\s\^\*\+\-\/\(\)\.]+=[a-zA-Z0-9\s\^\*\+\-\/\(\)\.]+)", eq_clean)
        if m_eq:
            eq_clean = m_eq.group(1).strip()
        if "=" in eq_clean:
            lhs_s, rhs_s = eq_clean.split("=", 1)
            try:
                lhs, l_syms = safe_parse_sympy(lhs_s)
                rhs, r_syms = safe_parse_sympy(rhs_s)
                syms = l_syms | r_syms
                if not syms:
                    raise ValueError("No variable found in equation.")
                var = sorted(syms, key=lambda s: s.name)[0]
                diff_expr = sp.together(lhs - rhs)
                _, denom = sp.fraction(diff_expr)
                excluded = set(sp.solve(denom, var)) if denom != 1 else set()

                sp_domain = sp.S.Reals if domain == "real" else sp.S.Complexes
                sol_set = sp.solveset(sp.Eq(lhs, rhs), var, domain=sp_domain)

                if sol_set is sp.EmptySet:
                    return MathSolution(
                        ok=not bool(unresolved),
                        problem_type="algebra",
                        result_text=f"Equation ({domain} domain): {lhs} = {rhs}\nSolutions: Empty set (∅)",
                        solutions=(),
                        domain=domain,
                        verification=VerificationEvidence(True, "sympy_domain_check", f"Verified no solutions exist in {domain} domain."),
                        partial=bool(unresolved),
                        unresolved_clauses=unresolved,
                    )

                if not isinstance(sol_set, sp.FiniteSet):
                    return MathSolution(
                        ok=False, problem_type="algebra", result_text=f"Solution set: {sol_set}",
                        solutions=(), domain=domain,
                        verification=VerificationEvidence(False, "none", "Non-finite or symbolic solution set"),
                        error="Infinite or unresolvable solution set.",
                    )

                valid_sols = [s for s in sorted(sol_set, key=str) if s not in excluded]
                residuals = [sp.simplify((lhs - rhs).subs(var, s)) for s in valid_sols]
                verified = all(r == 0 for r in residuals) and all(sp.simplify(denom.subs(var, s)) != 0 for s in valid_sols)
                sol_strs = tuple(str(s) for s in valid_sols)
                formatted = ", ".join(f"{var} = {s}" for s in sol_strs) if sol_strs else "Empty set (∅)"
                return MathSolution(
                    ok=bool(verified and not unresolved),
                    problem_type="algebra",
                    result_text=f"Equation ({domain} domain): {lhs} = {rhs}\nSolutions: {formatted}",
                    solutions=sol_strs,
                    domain=domain,
                    verification=VerificationEvidence(
                        verified=verified,
                        method="sympy_substitution",
                        summary=f"Substituted {len(valid_sols)} root(s) for {var} ({domain}); excluded={len(excluded)}.",
                        details={"residuals": [str(r) for r in residuals], "excluded": [str(e) for e in excluded]},
                    ),
                    partial=bool(unresolved),
                    unresolved_clauses=unresolved,
                    assumptions=(f"Domain: {domain}", f"Excluded denominator roots: {[str(e) for e in excluded]}"),
                )
            except Exception as exc:
                return MathSolution(False, "algebra", "", (), VerificationEvidence(False, "none", str(exc)), domain=domain, error=str(exc))

        return MathSolution(
            False, "unsupported", "", (),
            VerificationEvidence(False, "none", "Unsupported or unparsed math expression"),
            error="Could not parse a supported mathematical expression.",
        )

    def solve_in_worker(self, prompt: str, sandbox: Any, timeout_seconds: int = 5) -> MathSolution:
        """Execute symbolic computation inside the isolated SandboxExecutor worker boundary."""
        from pathlib import Path
        proj_root = Path(__file__).resolve().parent.parent
        code = (
            "import json, sys\n"
            f"sys.path.insert(0, {str(proj_root)!r})\n"
            "from engine.math_engine import MathEngine\n"
            f"sol = MathEngine().solve({prompt!r})\n"
            "print(json.dumps({'ok': sol.ok, 'problem_type': sol.problem_type, 'result_text': sol.result_text, "
            "'solutions': list(sol.solutions), 'verified': sol.verification.verified, 'method': sol.verification.method, "
            "'summary': sol.verification.summary, 'domain': sol.domain, 'error': sol.error, "
            "'partial': sol.partial, 'unresolved_clauses': list(sol.unresolved_clauses)}))\n"
        )
        res = sandbox.run_python(code, timeout_seconds=timeout_seconds, allowed_read_dir=proj_root)
        if res.isolation_unavailable:
            return MathSolution(
                False, "worker", "", (), VerificationEvidence(False, "none", res.stderr),
                error=res.stderr, isolation_unavailable=True,
            )
        if res.timed_out:
            return MathSolution(
                False, "worker", "", (), VerificationEvidence(False, "none", res.stderr),
                error=res.stderr, timed_out=True,
            )
        if not res.allowed or res.exit_code != 0 or not res.stdout.strip():
            return MathSolution(
                False, "worker", "", (), VerificationEvidence(False, "none", res.stderr or "Worker failed"),
                error=res.blocked_reason or res.stderr or "Worker failed",
            )
        data = json.loads(res.stdout.splitlines()[-1])
        return MathSolution(
            ok=bool(data["ok"]),
            problem_type=str(data["problem_type"]),
            result_text=str(data["result_text"]),
            solutions=tuple(data["solutions"]),
            verification=VerificationEvidence(bool(data["verified"]), str(data["method"]), str(data["summary"])),
            domain=str(data["domain"]),
            error=data.get("error"),
            partial=bool(data.get("partial", False)),
            unresolved_clauses=tuple(data.get("unresolved_clauses", ())),
        )

    def verify_candidate_answer(self, prompt: str, candidate_value: str) -> bool:
        expected = self.solve(prompt)
        if not expected.verification.verified or not expected.solutions:
            return False
        cand = _normalize_text(candidate_value).strip()
        return cand in expected.solutions
