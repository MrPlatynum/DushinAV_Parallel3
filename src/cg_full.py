#!/usr/bin/env python3
"""
Метод сопряжённых градиентов, полная параллельная версия (программа 3-1).

Матрица A разбита по строкам, векторы x, p, r, q длины N — по частям между процессами.
Запуск: mpiexec -n 4 python src/cg_full.py [--data-dir data] [--alpha 0] [--tol 0]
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
    A_part,
    b_part,
    x_part,
    N,
    rcounts_N,
    displs_N,
    comm,
    alpha=0.0,
    tol=0.0,
    maxiter=None,
    timer=None,
):
    """Возвращает (x_part, число итераций). x_part изменяется на месте."""
    timer = timer or CommTimer()
    maxiter = N if maxiter is None else maxiter
    N_part = x_part.size
    x = np.empty(N, dtype=np.float64)
    p = np.empty(N, dtype=np.float64)
    r_part = np.empty(N_part, dtype=np.float64)
    q_part = np.empty(N_part, dtype=np.float64)
    p_part = np.zeros(N_part, dtype=np.float64)
    scal_local = np.empty(1, dtype=np.float64)
    scal = np.empty(1, dtype=np.float64)

    def parallel_dot(u_part, v_part):
        scal_local[0] = np.dot(u_part, v_part)
        timer(comm.Allreduce, [scal_local, MPI.DOUBLE], [scal, MPI.DOUBLE], op=MPI.SUM)
        return scal[0]

    pq = rr0 = 0.0
    s = 1
    while s <= maxiter:
        if s == 1:
            timer(
                comm.Allgatherv,
                [x_part, N_part, MPI.DOUBLE],
                [x, rcounts_N, displs_N, MPI.DOUBLE],
            )
            r_temp = np.dot(A_part.T, np.dot(A_part, x) - b_part)
            timer(
                comm.Reduce_scatter,
                [r_temp, N, MPI.DOUBLE],
                [r_part, N_part, MPI.DOUBLE],
                recvcounts=rcounts_N,
                op=MPI.SUM,
            )
            r_part += alpha * x_part
        else:
            r_part -= q_part / pq

        rr = parallel_dot(r_part, r_part)
        if s == 1:
            rr0 = rr
        if should_stop(rr, rr0, tol):
            break
        p_part += r_part / rr

        timer(
            comm.Allgatherv,
            [p_part, N_part, MPI.DOUBLE],
            [p, rcounts_N, displs_N, MPI.DOUBLE],
        )
        q_temp = np.dot(A_part.T, np.dot(A_part, p))
        timer(
            comm.Reduce_scatter,
            [q_temp, N, MPI.DOUBLE],
            [q_part, N_part, MPI.DOUBLE],
            recvcounts=rcounts_N,
            op=MPI.SUM,
        )
        q_part += alpha * p_part

        # (p, q) нужно и здесь, и на следующей итерации при обновлении r: считаем один раз.
        pq = parallel_dot(p_part, q_part)
        x_part -= p_part / pq
        s += 1
    return x_part, s - 1


def solve(comm, A=None, b=None, alpha=0.0, tol=0.0, maxiter=None):
    """A и b нужны только на процессе 0; x возвращается только на нём. Результат: (x, info)."""
    rank = comm.Get_rank()
    numprocs = comm.Get_size()

    M, N = broadcast_sizes(comm, A)
    rcounts_M, displs_M = auxiliary_arrays_determination(M, numprocs)
    rcounts_N, displs_N = auxiliary_arrays_determination(N, numprocs)
    A_part = scatter_blocks(comm, A, rcounts_M, displs_M, (N,))
    b_part = scatter_blocks(comm, b, rcounts_M, displs_M)
    x0 = np.zeros(N, dtype=np.float64) if rank == 0 else None
    x_part = scatter_blocks(comm, x0, rcounts_N, displs_N)

    timer = CommTimer()
    comm.Barrier()
    t0 = MPI.Wtime()
    x_part, iterations = conjugate_gradient_method(
        A_part, b_part, x_part, N, rcounts_N, displs_N, comm, alpha, tol, maxiter, timer
    )
    loop = MPI.Wtime() - t0

    x = np.empty(N, dtype=np.float64) if rank == 0 else None
    recvbuf = [x, rcounts_N, displs_N, MPI.DOUBLE] if rank == 0 else None
    comm.Gatherv([x_part, MPI.DOUBLE], recvbuf, root=0)
    return x, {"iterations": iterations, "loop": loop, "comm": timer.total}


def main():
    run(
        solve,
        "Метод сопряжённых градиентов, полная параллельная версия",
        "Results_full.dat",
    )


if __name__ == "__main__":
    main()
