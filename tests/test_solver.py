from pathlib import Path

from sparse_solver.solver import solve_matrix_market


EXAMPLE = Path(__file__).parents[1] / "examples" / "small.mtx"


def test_direct_manufactured_solution() -> None:
    result = solve_matrix_market(EXAMPLE, solver="direct")

    assert result["status"] == "success"
    assert result["shape"] == [5, 5]
    assert result["relative_residual_2"] < 1.0e-12
    assert result["relative_forward_error_2"] < 1.0e-12


def test_cg_manufactured_solution() -> None:
    result = solve_matrix_market(
        EXAMPLE,
        solver="cg",
        rtol=1.0e-10,
    )

    assert result["status"] == "success"
    assert result["relative_residual_2"] < 1.0e-9