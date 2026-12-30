from __future__ import annotations

import time

from ortools.sat.python import cp_model

from app.core.problem import RoutingProblem
from app.core.solvers.base import SolverResult

SCALE = 1_000_000_000  

def solve_cpsat(problem: RoutingProblem, time_limit_s: float = 10.0, workers: int = 8) -> SolverResult:
    t0 = time.perf_counter()
    m = cp_model.CpModel()
    x = [m.NewBoolVar(o.name) for o in problem.options]

    for idxs in problem.group_options.values():
        m.AddExactlyOne(x[i] for i in idxs)

    w = problem.weights
    lin_d, _ = problem.components["distance"]
    lin_t, _ = problem.components["time"]
    lin_o, quad_o = problem.components["overflow"]
    n_res = max(len(problem.resources), 1)

    terms = []
    for i in range(problem.num_variables):
        c = w.distance * lin_d.get(i, 0) + w.time * lin_t.get(i, 0) + w.overflow * lin_o.get(i, 0)
        if c:
            terms.append(round(c * SCALE) * x[i])

    for rid, users in problem.resource_users.items():
        cap = problem.resources[rid].capacity
        max_load = sum(problem.options[a].group_size for a in users)
        load = m.NewIntVar(0, max_load, f"load_{rid}")
        m.Add(load == sum(problem.options[a].group_size * x[a] for a in users))
        sq = m.NewIntVar(0, max_load ** 2, f"sq_{rid}")
        m.AddMultiplicationEquality(sq, [load, load])
        coef = round(w.congestion * SCALE / (cap ** 2 * n_res))
        if coef:
            terms.append(coef * sq)


    for (a, b), c in quad_o.items():
        y = m.NewBoolVar(f"and_{a}_{b}")
        m.AddBoolAnd([x[a], x[b]]).OnlyEnforceIf(y)
        m.AddBoolOr([x[a].Not(), x[b].Not()]).OnlyEnforceIf(y.Not())
        terms.append(round(w.overflow * c * SCALE) * y)

    m.Minimize(sum(terms))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_s
    solver.parameters.num_workers = workers
    status = solver.Solve(m)
    runtime = time.perf_counter() - t0

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return SolverResult("classical_cpsat", "infeasible", [0] * problem.num_variables, runtime)
    bits = [int(solver.Value(v)) for v in x]
    return SolverResult.build(
        problem, "classical_cpsat", "optimal" if status == cp_model.OPTIMAL else "feasible",
        bits, runtime, cpsat_wall_time=solver.WallTime(),
    )
