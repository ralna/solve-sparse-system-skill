from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.io import mmread
from scipy.sparse import csr_array, issparse
from scipy.sparse.linalg import cg, gmres, spsolve


SolverName = Literal["auto", "direct", "cg", "gmres"]
RhsMode = Literal["ones", "random"]


def _load_sparse_matrix(path: str | Path) -> csr_array:
    matrix_path = Path(path).expanduser().resolve()

    if not matrix_path.is_file():
        raise FileNotFoundError(f"Matrix file not found: {matrix_path}")

    # Request a sparse array explicitly, avoiding dependence on the
    # evolving SciPy default for sparse matrix versus sparse array.
    A = mmread(matrix_path, spmatrix=False)

    if not issparse(A):
        raise ValueError(
            "The Matrix Market file produced a dense matrix. "
            "This workflow is intended for sparse matrices."
        )

    A = csr_array(A)

    if A.ndim != 2:
        raise ValueError(f"Expected a two-dimensional matrix; got ndim={A.ndim}")

    if A.shape[0] != A.shape[1]:
        raise ValueError(
            f"A linear solve requires a square matrix; got shape {A.shape}"
        )

    if A.shape[0] == 0:
        raise ValueError("The matrix is empty.")

    if not np.all(np.isfinite(A.data)):
        raise ValueError("The matrix contains NaN or infinite values.")

    return A


def _load_rhs(path: str | Path, n: int) -> np.ndarray:
    rhs_path = Path(path).expanduser().resolve()

    if not rhs_path.is_file():
        raise FileNotFoundError(f"RHS file not found: {rhs_path}")

    rhs_data = mmread(rhs_path, spmatrix=False)

    if issparse(rhs_data):
        rhs_data = rhs_data.toarray()

    b = np.asarray(rhs_data, dtype=float).reshape(-1)

    if b.size != n:
        raise ValueError(
            f"RHS length {b.size} is incompatible with matrix dimension {n}."
        )

    if not np.all(np.isfinite(b)):
        raise ValueError("The RHS contains NaN or infinite values.")

    return b


def solve_matrix_market(
    matrix_path: str | Path,
    rhs_path: str | Path | None = None,
    solver: SolverName = "auto",
    rhs_mode: RhsMode = "ones",
    rtol: float = 1.0e-8,
    maxiter: int | None = None,
    random_seed: int = 0,
    include_solution: bool = False,
) -> dict[str, Any]:
    """
    Load and solve A x = b from Matrix Market data.

    If rhs_path is absent, manufacture a known solution x_true and set
    b = A @ x_true. This permits calculation of both residual and
    forward error.
    """
    if rtol <= 0.0:
        raise ValueError("rtol must be positive.")

    load_start = time.perf_counter()
    A = _load_sparse_matrix(matrix_path)
    load_seconds = time.perf_counter() - load_start

    n = A.shape[0]
    x_true: np.ndarray | None = None

    if rhs_path is not None:
        b = _load_rhs(rhs_path, n)
        rhs_description = "read from Matrix Market file"
    else:
        if rhs_mode == "ones":
            x_true = np.ones(n)
        elif rhs_mode == "random":
            rng = np.random.default_rng(random_seed)
            x_true = rng.standard_normal(n)
        else:
            raise ValueError(f"Unsupported rhs_mode: {rhs_mode}")

        b = np.asarray(A @ x_true).reshape(-1)
        rhs_description = f"manufactured from x_true={rhs_mode}"

    chosen_solver = "direct" if solver == "auto" else solver

    solve_start = time.perf_counter()

    if chosen_solver == "direct":
        x = np.asarray(spsolve(A, b)).reshape(-1)
        solver_info = 0

    elif chosen_solver == "cg":
        x, solver_info = cg(A, b, rtol=rtol, atol=0.0, maxiter=maxiter)
        x = np.asarray(x).reshape(-1)

    elif chosen_solver == "gmres":
        x, solver_info = gmres(
            A,
            b,
            rtol=rtol,
            atol=0.0,
            maxiter=maxiter,
        )
        x = np.asarray(x).reshape(-1)

    else:
        raise ValueError(f"Unsupported solver: {chosen_solver}")

    solve_seconds = time.perf_counter() - solve_start

    if not np.all(np.isfinite(x)):
        raise RuntimeError("The computed solution contains NaN or infinity.")

    residual = np.asarray(A @ x).reshape(-1) - b
    residual_norm = float(np.linalg.norm(residual))
    rhs_norm = float(np.linalg.norm(b))
    relative_residual = residual_norm / rhs_norm if rhs_norm > 0 else residual_norm

    result: dict[str, Any] = {
        "status": "success" if solver_info == 0 else "solver_warning",
        "matrix_path": str(Path(matrix_path).expanduser().resolve()),
        "shape": [int(A.shape[0]), int(A.shape[1])],
        "nnz": int(A.nnz),
        "density": float(A.nnz / (A.shape[0] * A.shape[1])),
        "dtype": str(A.dtype),
        "solver_requested": solver,
        "solver_used": chosen_solver,
        "solver_info": int(solver_info),
        "rhs": rhs_description,
        "rtol": float(rtol),
        "load_seconds": float(load_seconds),
        "solve_seconds": float(solve_seconds),
        "residual_norm_2": residual_norm,
        "relative_residual_2": float(relative_residual),
    }

    if x_true is not None:
        true_norm = float(np.linalg.norm(x_true))
        forward_error = float(np.linalg.norm(x - x_true))
        result["forward_error_norm_2"] = forward_error
        result["relative_forward_error_2"] = (
            forward_error / true_norm if true_norm > 0 else forward_error
        )

    if include_solution:
        result["solution"] = x.tolist()
    else:
        result["solution_preview"] = x[: min(10, n)].tolist()
        result["solution_length"] = int(n)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Solve a sparse linear system stored in Matrix Market format."
    )
    parser.add_argument("matrix_path")
    parser.add_argument("--rhs-path")
    parser.add_argument(
        "--solver",
        choices=["auto", "direct", "cg", "gmres"],
        default="auto",
    )
    parser.add_argument(
        "--rhs-mode",
        choices=["ones", "random"],
        default="ones",
    )
    parser.add_argument("--rtol", type=float, default=1.0e-8)
    parser.add_argument("--maxiter", type=int)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--include-solution", action="store_true")
    args = parser.parse_args()

    result = solve_matrix_market(
        matrix_path=args.matrix_path,
        rhs_path=args.rhs_path,
        solver=args.solver,
        rhs_mode=args.rhs_mode,
        rtol=args.rtol,
        maxiter=args.maxiter,
        random_seed=args.random_seed,
        include_solution=args.include_solution,
    )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
