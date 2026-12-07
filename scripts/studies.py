#!/usr/bin/env python3
"""
Дополнительное задание: ранняя остановка и регуляризация Тихонова; результаты — в report/.

Численные свойства метода от числа процессов не зависят (с точностью до округления),
поэтому опыты выполняются на одном процессе: python scripts/studies.py
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import csv  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from mpi4py import MPI  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cg_full import solve  # noqa: E402
from generate_data import make_system  # noqa: E402
from mpi_common import reference_solution  # noqa: E402

COMM = MPI.COMM_SELF
TOLS = [1e-1, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 0.0]
ALPHAS = [0.0] + [10.0**k for k in range(-12, 1)]


def rel(u, v):
    return float(np.linalg.norm(u - v) / np.linalg.norm(v))


def ill_conditioned_system(M=1000, N=500, width=0.05, noise=1e-2, seed=1):
    """Размытие гауссовым ядром (интегральное уравнение первого рода); b с шумом."""
    t = (np.arange(M) + 0.5) / M
    grid = (np.arange(N) + 0.5) / N
    A = np.exp(-((t[:, None] - grid[None, :]) ** 2) / (2 * width**2)) / N
    x_true = np.sin(2 * np.pi * grid) + 0.5 * np.cos(6 * np.pi * grid)
    b_exact = A @ x_true
    rng = np.random.default_rng(seed)
    b = b_exact + noise * np.linalg.norm(b_exact) / np.sqrt(M) * rng.standard_normal(M)
    return A, b, x_true


def timed_solve(A, b, repeats=3, **kwargs):
    runs = [solve(COMM, A, b, **kwargs) for _ in range(repeats)]
    return (
        runs[-1][0],
        runs[-1][1]["iterations"],
        float(np.median([r[1]["loop"] for r in runs])),
    )


def convergence(A, b, x_ref, x_true, iterations):
    rows = []
    for k in iterations:
        x, _ = solve(COMM, A, b, maxiter=k)
        rows.append(
            {
                "iteration": k,
                "gradient": float(np.linalg.norm(A.T @ (A @ x - b))),
                "error_ref": rel(x, x_ref),
                "error_true": rel(x, x_true),
            }
        )
    return rows


def early_stopping(A, b, x_ref):
    rows = []
    for tol in TOLS:
        x, iters, t = timed_solve(A, b, tol=tol)
        rows.append(
            {"tol": tol, "iterations": iters, "time": t, "error_ref": rel(x, x_ref)}
        )
        print(
            f"tol={tol:g}: {iters} iterations, {t * 1e3:.2f} ms, error {rows[-1]['error_ref']:.2e}"
        )
    return rows


def regularization(A, b, x_true):
    rows = []
    for alpha in ALPHAS:
        x, info = solve(COMM, A, b, alpha=alpha)
        x_exact = reference_solution(A, b, alpha)
        rows.append(
            {
                "alpha": alpha,
                "iterations": info["iterations"],
                "error_cg": rel(x, x_true),
                "error_exact": rel(x_exact, x_true),
                "residual": float(np.linalg.norm(A @ x - b) / np.linalg.norm(b)),
                "norm_x": float(np.linalg.norm(x)),
            }
        )
        print(
            f"alpha={alpha:g}: CG error {rows[-1]['error_cg']:.3e}, "
            f"exact regularized error {rows[-1]['error_exact']:.3e}"
        )
    return rows


def plot(conv_good, conv_ill, reg, solutions, x_true):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    k = [r["iteration"] for r in conv_good]
    g0 = conv_good[0]["gradient"]
    axes[0].semilogy(
        k, [r["gradient"] / g0 for r in conv_good], label="||A^T(Ax - b)||, норм."
    )
    axes[0].semilogy(
        k, [r["error_ref"] for r in conv_good], label="||x - x_lstsq|| / ||x_lstsq||"
    )
    axes[0].set_title("Хорошо обусловленная система 1000 x 500")
    axes[1].semilogy(
        [r["iteration"] for r in conv_ill],
        [r["error_true"] for r in conv_ill],
        label="||x - x_true|| / ||x_true||",
    )
    axes[1].set_title("Размытие гауссовым ядром 1000 x 500, шум 1 %")
    for ax in axes:
        ax.set_xlabel("итерация")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORT / "convergence.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    positive = [r for r in reg if r["alpha"] > 0]
    alphas = [r["alpha"] for r in positive]
    axes[0].loglog(
        alphas, [r["error_cg"] for r in positive], "o-", label="метод сопр. градиентов"
    )
    axes[0].loglog(
        alphas,
        [r["error_exact"] for r in positive],
        "s--",
        label="solve(A^T A + alpha I)",
    )
    axes[0].axhline(reg[0]["error_cg"], color="red", linestyle=":", label="alpha = 0")
    axes[0].set_xlabel("alpha")
    axes[0].set_ylabel("||x - x_true|| / ||x_true||")
    axes[0].set_title("Ошибка в зависимости от alpha")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=8)
    for label, x in solutions.items():
        axes[1].plot(x, label=label, lw=1.5)
    axes[1].plot(x_true, "k--", lw=1.2, label="x_true")
    axes[1].set_ylim(-3, 3)
    axes[1].set_xlabel("i")
    axes[1].set_title("Решения при разных alpha")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORT / "regularization.png", dpi=130)
    plt.close(fig)


def save_csv(filename, rows):
    with open(REPORT / filename, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    REPORT.mkdir(exist_ok=True)
    A, b, x_true = make_system(1000, 500)
    x_ref = reference_solution(A, b)
    conv_good = convergence(
        A, b, x_ref, x_true, list(range(1, 61)) + [100, 200, 300, 400, 500]
    )
    stops = early_stopping(A, b, x_ref)

    A_ill, b_ill, x_true_ill = ill_conditioned_system()
    conv_ill = convergence(
        A_ill,
        b_ill,
        reference_solution(A_ill, b_ill),
        x_true_ill,
        [1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 60, 80, 100, 150, 200, 300, 400, 500],
    )
    reg = regularization(A_ill, b_ill, x_true_ill)
    best = min((r for r in reg if r["alpha"] > 0), key=lambda r: r["error_cg"])
    solutions = {
        f"alpha = {a:g}": solve(COMM, A_ill, b_ill, alpha=a)[0]
        for a in (1e-8, best["alpha"], 1e-1)
    }

    save_csv("early_stopping.csv", stops)
    save_csv("regularization.csv", reg)
    with open(REPORT / "studies.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "convergence": conv_good,
                "convergence_ill": conv_ill,
                "early_stopping": stops,
                "regularization": reg,
                "best_alpha": best["alpha"],
                "cond_ill": float(np.linalg.cond(A_ill)),
            },
            f,
            indent=2,
        )
    plot(conv_good, conv_ill, reg, solutions, x_true_ill)
    print(f"Saved to {REPORT}")


if __name__ == "__main__":
    main()
