#!/usr/bin/env python3
"""Замер цикла метода при P процессах: mpiexec -n P python scripts/benchmark_worker.py M N ITERS REPEATS"""

import json
import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cg_full  # noqa: E402
import cg_simple  # noqa: E402
from generate_data import make_system  # noqa: E402

VERSIONS = {"full": cg_full, "simple": cg_simple}
WARMUP = 1


def measure(comm, solve, A, b, iters, repeats):
    """Медиана по повторам от максимума по процессам: время цикла, обменов и одной итерации."""
    loops, comms, per_iter = [], [], []
    for it in range(WARMUP + repeats):
        x, info = solve(comm, A, b, maxiter=iters)
        local = np.array([info["loop"], info["comm"]])
        worst = np.empty(2)
        comm.Reduce(local, worst, op=MPI.MAX, root=0)
        if it >= WARMUP:
            loops.append(worst[0])
            comms.append(worst[1])
            per_iter.append(worst[0] / info["iterations"])
    if comm.Get_rank() != 0:
        return None, None
    stats = {"loop": float(np.median(loops)), "comm": float(np.median(comms))}
    stats["iteration"] = float(np.median(per_iter))
    stats["iterations"] = info["iterations"]
    return stats, x


def main():
    M, N, iters, repeats = map(int, sys.argv[1:5])
    comm = MPI.COMM_WORLD
    A = b = None
    if comm.Get_rank() == 0:
        A, b, _ = make_system(M, N)
    row = {"M": M, "N": N, "iters": iters, "p": comm.Get_size()}
    solutions = {}
    for name, module in VERSIONS.items():
        stats, x = measure(comm, module.solve, A, b, iters, repeats)
        if comm.Get_rank() == 0:
            row[name] = stats
            solutions[name] = x
    if comm.Get_rank() == 0:
        diff = np.linalg.norm(solutions["full"] - solutions["simple"])
        row["versions_diff"] = float(diff / np.linalg.norm(solutions["full"]))
        print(json.dumps(row))


if __name__ == "__main__":
    main()
