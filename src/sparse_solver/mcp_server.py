from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
from mcp.server import MCPServer
from scipy.io import mmread
from scipy.sparse import csr_array, issparse

from sparse_solver.solver import solve_matrix_market as solve_impl


mcp = MCPServer("sparse-linear-solver")


@mcp.tool()
def inspect_matrix_market(matrix_path: str) -> dict[str, Any]:
    """
    Inspect a local Matrix Market coefficient matrix.

    Returns its dimensions, number of stored nonzeros, density, dtype,
    and basic validity information. This does not determine positive
    definiteness and does not solve a linear system.
    """
    path = Path(matrix_path).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(f"Matrix file not found: {path}")

    A = mmread(path, spmatrix=False)

    if not issparse(A):
        raise ValueError(
            "The Matrix Market file contains a dense matrix; "
            "this server is intended for sparse matrices."
        )

    A = csr_array(A)

    rows, cols = A.shape
    finite = bool(np.all(np.isfinite(A.data)))

    return {
        "matrix_path": str(path),
        "shape": [int(rows), int(cols)],
        "square": bool(rows == cols),
        "nnz": int(A.nnz),
        "density": float(A.nnz / (rows * cols)) if rows * cols else 0.0,
        "dtype": str(A.dtype),
        "finite_entries": finite,
        "notes": [
            "Structural symmetry and positive definiteness are not established "
            "by this inspection."
        ],
    }


@mcp.tool()
def solve_sparse_system(
    matrix_path: str,
    rhs_path: str | None = None,
    solver: Literal["auto", "direct", "cg", "gmres"] = "auto",
    rhs_mode: Literal["ones", "random"] = "ones",
    rtol: float = 1.0e-8,
    maxiter: int | None = None,
    random_seed: int = 0,
    include_solution: bool = False,
) -> dict[str, Any]:
    """
    Solve A x = b from Matrix Market files.

    matrix_path is a local Matrix Market coefficient matrix.
    If rhs_path is omitted, the tool manufactures a known solution and
    forms b=A*x_true, allowing forward-error measurement.

    Use CG only when A is known to be symmetric positive definite.
    Use GMRES for a general nonsymmetric iterative solve.
    Use direct for the conservative default.
    """
    return solve_impl(
        matrix_path=matrix_path,
        rhs_path=rhs_path,
        solver=solver,
        rhs_mode=rhs_mode,
        rtol=rtol,
        maxiter=maxiter,
        random_seed=random_seed,
        include_solution=include_solution,
    )


if __name__ == "__main__":
    mcp.run()