"""Общие части обеих версий метода сопряжённых градиентов."""

import argparse
from pathlib import Path

import numpy as np
from mpi4py import MPI

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Невязка ниже уровня ошибок округления: дальше x не меняется, а p += r / (r, r) переполнится.
RR_FLOOR = np.finfo(np.float64).eps ** 2


def should_stop(rr, rr0, tol):
    return rr <= max(tol * tol, RR_FLOOR) * rr0


def auxiliary_arrays_determination(M, numprocs):
    if M < 0 or numprocs < 1:
        raise ValueError("нужно M >= 0 и numprocs >= 1")
    ave, res = divmod(M, numprocs)
    rcounts = np.empty(numprocs, dtype=np.int32)
    displs = np.empty(numprocs, dtype=np.int32)
    displs[0] = 0
    for k in range(numprocs):
        rcounts[k] = ave + 1 if k < res else ave
        if k > 0:
            displs[k] = displs[k - 1] + rcounts[k - 1]
    return rcounts, displs


def scatter_blocks(comm, data, rcounts, displs, row_shape=()):
    """
    Раздаёт блоки подряд идущих строк data (нужна только на процессе 0).

    row_shape=() — data вектор, row_shape=(N,) — матрица M x N. Процесс 0 получает
    срез data без копирования.
    """
    rank = comm.Get_rank()
    row_size = int(np.prod(row_shape))
    # Scatterv считает в элементах MPI.DOUBLE, а не в строках.
    if rank == 0:
        comm.Scatterv(
            [data, rcounts * row_size, displs * row_size, MPI.DOUBLE],
            MPI.IN_PLACE,
            root=0,
        )
        return data[: rcounts[0]]
    part = np.empty((rcounts[rank], *row_shape), dtype=np.float64)
    comm.Scatterv(None, [part, MPI.DOUBLE], root=0)
    return part


def broadcast_sizes(comm, A):
    sizes = np.zeros(2, dtype=np.int64)
    if comm.Get_rank() == 0:
        sizes[:] = A.shape
    comm.Bcast([sizes, MPI.INT64_T], root=0)
    return int(sizes[0]), int(sizes[1])


class CommTimer:
    """Вызывает операцию MPI и накапливает время, проведённое в обменах."""

    def __init__(self):
        self.total = 0.0

    def __call__(self, operation, *args, **kwargs):
        t0 = MPI.Wtime()
        operation(*args, **kwargs)
        self.total += MPI.Wtime() - t0


def resolve_path(filename):
    path = Path(filename)
    if path.is_absolute() or path.exists():
        return path
    return PROJECT_ROOT / path


def read_numbers(filename):
    text = resolve_path(filename).read_text(encoding="utf-8")
    return np.array(text.split(), dtype=np.float64)


def read_input(data_dir="data"):
    """A размера M x N и b длины M."""
    data_dir = Path(data_dir)
    values = resolve_path(data_dir / "in.dat").read_text(encoding="utf-8").split()
    if len(values) < 2:
        raise ValueError("in.dat: ожидаются два числа N и M")
    N, M = int(values[0]), int(values[1])
    if N <= 0 or M <= 0:
        raise ValueError("in.dat: размеры матрицы должны быть положительными")
    A = read_numbers(data_dir / "AData.dat")
    if A.size != M * N:
        raise ValueError(
            f"AData.dat: прочитано {A.size} чисел, ожидалось M*N = {M * N}"
        )
    b = read_numbers(data_dir / "bData.dat")
    if b.size != M:
        raise ValueError(f"bData.dat: длина вектора {b.size}, ожидалось M = {M}")
    return A.reshape(M, N), b


def load_on_root(comm, data_dir):
    A = b = None
    error = None
    if comm.Get_rank() == 0:
        try:
            A, b = read_input(data_dir)
        except (OSError, ValueError) as exc:
            error = str(exc)
    # Без этой рассылки остальные процессы зависли бы в ожидании Bcast от упавшего процесса 0.
    error = comm.bcast(error, root=0)
    if error is not None:
        if comm.Get_rank() == 0:
            print(f"Input error: {error}", flush=True)
        raise SystemExit(1)
    return A, b


def reference_solution(A, b, alpha=0.0):
    """Решение задачи наименьших квадратов, с регуляризацией — через нормальные уравнения."""
    if alpha == 0.0:
        return np.linalg.lstsq(A, b, rcond=None)[0]
    N = A.shape[1]
    return np.linalg.solve(A.T @ A + alpha * np.eye(N), A.T @ b)


def write_vector(filename, x):
    np.savetxt(filename, x, fmt="%.15e")


def run(solve, description, default_output):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--data-dir", default="data", help="каталог с in.dat, AData.dat, bData.dat"
    )
    parser.add_argument("--output", default=default_output)
    parser.add_argument(
        "--alpha", type=float, default=0.0, help="параметр регуляризации Тихонова"
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=0.0,
        help="остановка при ||r|| < tol * ||r0||; 0 — до N итераций",
    )
    parser.add_argument("--maxiter", type=int, default=None, help="по умолчанию N")
    args = parser.parse_args()
    if args.alpha < 0 or args.tol < 0:
        parser.error("alpha и tol должны быть неотрицательными")

    comm = MPI.COMM_WORLD
    A, b = load_on_root(comm, args.data_dir)
    x, info = solve(comm, A, b, args.alpha, args.tol, args.maxiter)
    loop = comm.reduce(info["loop"], op=MPI.MAX, root=0)
    comm_time = comm.reduce(info["comm"], op=MPI.MAX, root=0)

    if comm.Get_rank() != 0:
        return
    x_ref = reference_solution(A, b, args.alpha)
    diff = np.linalg.norm(x - x_ref) / np.linalg.norm(x_ref)
    residual = np.linalg.norm(A @ x - b) / np.linalg.norm(b)
    write_vector(args.output, x)
    M, N = A.shape
    print(f"M = {M}, N = {N}, processes = {comm.Get_size()}, alpha = {args.alpha:g}")
    print(f"Iterations: {info['iterations']}")
    print(f"CG loop time: {loop:.6f} seconds (communication: {comm_time:.6f} s)")
    print(f"||Ax - b|| / ||b|| = {residual:.6e}")
    ref_name = "lstsq(A, b)" if args.alpha == 0.0 else "solve(A.T A + alpha I, A.T b)"
    print(f"||x - x_ref|| / ||x_ref|| = {diff:.3e}  (x_ref = numpy {ref_name})")
    if args.tol == 0.0:
        print(f"Check with numpy: {'OK' if diff < 1e-6 else 'MISMATCH'}")
    print(f"Result written to {args.output}")
