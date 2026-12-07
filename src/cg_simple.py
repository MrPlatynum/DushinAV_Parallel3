#!/usr/bin/env python3
"""
Метод сопряжённых градиентов, упрощённая параллельная версия (программа 3-2).

Матрица A разбита по строкам, векторы x, p, r, q хранятся целиком на каждом процессе.
Параллельны только A_part @ vec и A_part.T @ vec, остальное каждый процесс считает сам.
Запуск: mpiexec -n 4 python src/cg_simple.py [--data-dir data] [--alpha 0] [--tol 0]
"""

import numpy as np
from mpi4py import MPI

try:
    from mpi_common import (
        CommTimer,
        auxiliary_arrays_determination,
        broadcast_sizes,
        run,
        scatter_blocks,
        should_stop,
    )
except ImportError:
    from .mpi_common import (
        CommTimer,
        auxiliary_arrays_determination,
        broadcast_sizes,
        run,
        scatter_blocks,
        should_stop,
    )

__all__ = ["conjugate_gradient_method", "solve", "main"]


def conjugate_gradient_method(
    A_part, b_part, x, N, comm, alpha=0.0, tol=0.0, maxiter=None, timer=None
):
    """Возвращает (x, число итераций). x изменяется на месте и одинаков на всех процессах."""
    timer = timer or CommTimer()
    maxiter = N if maxiter is None else maxiter
    r = np.empty(N, dtype=np.float64)
    q = np.empty(N, dtype=np.float64)
    p = np.zeros(N, dtype=np.float64)

    pq = rr0 = 0.0
    s = 1
    while s <= maxiter:
        if s == 1:
            r_temp = np.dot(A_part.T, np.dot(A_part, x) - b_part)
            timer(
                comm.Allreduce, [r_temp, N, MPI.DOUBLE], [r, N, MPI.DOUBLE], op=MPI.SUM
            )
            r += alpha * x
        else:
            r -= q / pq

        rr = np.dot(r, r)
        if s == 1:
            rr0 = rr
        if should_stop(rr, rr0, tol):
            break
        p += r / rr

        q_temp = np.dot(A_part.T, np.dot(A_part, p))
        timer(comm.Allreduce, [q_temp, N, MPI.DOUBLE], [q, N, MPI.DOUBLE], op=MPI.SUM)
        q += alpha * p

        pq = np.dot(p, q)
        x -= p / pq
        s += 1
    return x, s - 1


def solve(comm, A=None, b=None, alpha=0.0, tol=0.0, maxiter=None):
    """A и b нужны только на процессе 0; x возвращается только на нём. Результат: (x, info)."""
    numprocs = comm.Get_size()

    M, N = broadcast_sizes(comm, A)
    rcounts_M, displs_M = auxiliary_arrays_determination(M, numprocs)
    A_part = scatter_blocks(comm, A, rcounts_M, displs_M, (N,))
    b_part = scatter_blocks(comm, b, rcounts_M, displs_M)
    x = np.zeros(N, dtype=np.float64)

    timer = CommTimer()
    comm.Barrier()
    t0 = MPI.Wtime()
    x, iterations = conjugate_gradient_method(
        A_part, b_part, x, N, comm, alpha, tol, maxiter, timer
    )
    loop = MPI.Wtime() - t0

    if comm.Get_rank() != 0:
        x = None
    return x, {"iterations": iterations, "loop": loop, "comm": timer.total}


def main():
    run(
        solve,
        "Метод сопряжённых градиентов, упрощённая параллельная версия",
        "Results_simple.dat",
    )


if __name__ == "__main__":
    main()
