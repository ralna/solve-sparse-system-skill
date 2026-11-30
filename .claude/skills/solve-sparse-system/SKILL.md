---
name: solve-sparse-system
description: Inspect and solve sparse linear systems supplied in Matrix Market format. Use when the user has a .mtx or .mtz.gz matrix, asks to solve Ax=b, wants to compare direct, CG, or GMRES solvers, or needs residual and forward-error diagnostics for a sparse solve.
argument-hint: "[matrix-file] [optional-rhs-file]"
allowed-tools: Bash(uv run python:*), Read
---

# Sparse linear-system workflow

Solve the requested sparse system reproducibly and report enough information
to assess whether the answer is trustworthy.

## Interpret the input

1. Treat the first Matrix Market file as the coefficient matrix A.
2. A second Matrix Market file, if supplied, is the right-hand side b.
3. If no b is supplied, do not silently use b=1.
   Manufacture a known solution:
   - default: x_true = ones(n)
   - then set b = A x_true
4. Explain that a manufactured RHS was used.

## Validate before solving

Require that:

- A is square and nonempty.
- Matrix and RHS entries are finite.
- The RHS dimension matches A.
- The requested solver is compatible with the user's stated matrix properties.

Do not infer positive definiteness solely from symmetry.

## Select the solver

- Use `direct` for the default small or moderate general sparse problem.
- Use `cg` only when the matrix is known or stated to be symmetric
  positive definite.
- Use `gmres` for a general nonsymmetric iterative solve.
- If the matrix properties are unknown, prefer `direct` rather than guessing.
- Do not claim that a method is scalable merely because it works on the
  example.

## Execute

Prefer the tools from the sparse-linear-solver MCP server.

Call inspect_matrix_market first unless the matrix was already inspected during the current task.
Check that the input is square, sparse, nonempty, and finite.
Choose the solver according to the rules above.
Call solve_sparse_system.
Do not request the complete solution vector unless the user explicitly asks for it.
Do not replace MCP tool results with a hand calculation.
If the MCP server is unavailable, state that clearly. For a project developer working in the repository, the local CLI may be used as a fallback:

uv run python -m sparse_solver.solver \
  "$MATRIX_PATH" \
  --solver "$SOLVER" \
  --rtol "$RTOL"

## Assess the result

Always inspect:

solver status and solver_info
matrix dimensions and number of nonzeros
solver used
relative residual
relative forward error, when a manufactured solution was used
load and solve times

A solver status of success is not sufficient by itself. Treat a result as numerically satisfactory only if its residual is consistent with the requested tolerance and the computed values are finite.

## Report

Report:

Matrix shape, nnz, and density.
How the RHS was obtained.
Solver and tolerance.
Load and solve times.
Relative residual.
Relative forward error when available.
Any warnings, assumptions, or limitations.

Do not paste a large solution vector. Show at most the preview returned by the solver unless the user asks for the complete vector.