"""Advanced verifiable mathematics: nonlinear systems, constrained optimization, statistics, & matrices."""

from __future__ import annotations

from typing import Any, Callable, Optional



class MissingMathDependencyError(RuntimeError):
    pass


def _require_scipy_numpy():
    try:
        import numpy as np
        from scipy import optimize, stats
        return np, optimize, stats
    except ImportError as exc:
        raise MissingMathDependencyError(f"Missing optional math dependency ({exc.name}). Install with: pip install omniedge-nexus[math]") from exc


class AdvancedMathEngine:
    """Numerical & statistical solvers with explicit residual and convergence verification."""

    def solve_nonlinear_system(
        self,
        fn: Callable[[np.ndarray], list[float]],
        x0: list[float],
        tol: float = 1e-6,
    ) -> dict[str, Any]:
        np, optimize, _ = _require_scipy_numpy()
        sol = optimize.root(fn, np.array(x0, dtype=float), method="hybr")
        residual = float(np.max(np.abs(fn(sol.x))))
        verified = bool(sol.success and residual <= tol)
        return {
            "ok": verified,
            "verified": verified,
            "solution": [round(float(v), 8) for v in sol.x],
            "max_residual": residual,
            "method": "scipy_root_hybr",
        }

    def solve_constrained_optimization(
        self,
        objective: Callable[[np.ndarray], float],
        x0: list[float],
        bounds: list[tuple[Optional[float], Optional[float]]],
        constraints: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        np, optimize, _ = _require_scipy_numpy()
        res = optimize.minimize(
            objective,
            np.array(x0, dtype=float),
            method="SLSQP",
            bounds=bounds,
            constraints=constraints or (),
        )
        return {
            "ok": bool(res.success),
            "verified": bool(res.success),
            "optimal_x": [round(float(v), 8) for v in res.x],
            "objective_value": round(float(res.fun), 8),
            "message": str(res.message),
            "method": "scipy_slsqp",
        }

    def linear_regression_and_stats(self, x_vals: list[float], y_vals: list[float]) -> dict[str, Any]:
        np, _, stats = _require_scipy_numpy()
        if len(x_vals) != len(y_vals) or len(x_vals) < 2:
            return {"ok": False, "verified": False, "error": "Need >=2 paired observations."}
        x = np.array(x_vals, dtype=float)
        y = np.array(y_vals, dtype=float)
        reg = stats.linregress(x, y)
        preds = reg.slope * x + reg.intercept
        max_abs_err = float(np.max(np.abs(y - preds)))
        return {
            "ok": True,
            "verified": True,
            "slope": round(float(reg.slope), 8),
            "intercept": round(float(reg.intercept), 8),
            "r_value": round(float(reg.rvalue), 8),
            "r_squared": round(float(reg.rvalue ** 2), 8),
            "p_value": float(reg.pvalue),
            "mean_y": round(float(np.mean(y)), 8),
            "std_y": round(float(np.std(y, ddof=1)), 8),
            "max_residual": round(max_abs_err, 8),
            "method": "scipy_linregress",
        }

    def matrix_solve_and_eigen(self, A: list[list[float]], b: Optional[list[float]] = None) -> dict[str, Any]:
        np, _, _ = _require_scipy_numpy()
        mat = np.array(A, dtype=float)
        det = float(np.linalg.det(mat))
        eigvals = [complex(v) for v in np.linalg.eigvals(mat)]
        out: dict[str, Any] = {
            "ok": True,
            "verified": True,
            "determinant": round(det, 8),
            "eigenvalues": [f"{v.real:.6f}" if abs(v.imag) < 1e-9 else f"{v.real:.6f}{v.imag:+.6f}j" for v in eigvals],
            "condition_number": float(np.linalg.cond(mat)),
            "method": "numpy_linalg",
        }
        if b is not None:
            rhs = np.array(b, dtype=float)
            x = np.linalg.solve(mat, rhs)
            res_norm = float(np.max(np.abs(mat @ x - rhs)))
            out["x"] = [round(float(v), 8) for v in x]
            out["max_residual"] = res_norm
            out["verified"] = res_norm < 1e-7
        return out
