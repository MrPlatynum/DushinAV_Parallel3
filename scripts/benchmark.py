#!/usr/bin/env python3
"""Ускорение и эффективность обеих версий; результаты сохраняются в report/."""

import os

# Иначе numpy.dot сам использовал бы несколько ядер и исказил сравнение по числу процессов.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import csv  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"
PROCS = [1, 2, 4, 8]
# (M, N, наибольшее число итераций, повторов). Метод останавливается раньше, когда невязка
# достигает уровня ошибок округления (около 100 итераций), поэтому сравнивается время одной итерации.
SIZES = [(1000, 500, 500, 20), (4000, 2000, 500, 5), (8000, 4000, 500, 3)]
VERSIONS = (("full", "полная (3-1)", "o"), ("simple", "упрощённая (3-2)", "s"))


def run_worker(M, N, iters, repeats, p):
    mpiexec = os.environ.get("MPIEXEC") or shutil.which("mpiexec")
    if mpiexec is None:
        sys.exit(
            "mpiexec не найден: добавьте MPI в PATH или задайте переменную MPIEXEC"
        )
    worker = str(ROOT / "scripts" / "benchmark_worker.py")
    cmd = [mpiexec, "-n", str(p), sys.executable, worker]
    cmd += [str(M), str(N), str(iters), str(repeats)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def speedups(rows, key):
    base = rows[0][key]["iteration"]
    return [base / r[key]["iteration"] for r in rows]


def plot(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sizes = list(dict.fromkeys((r["M"], r["N"]) for r in rows))
    fig, axes = plt.subplots(3, len(sizes), figsize=(5 * len(sizes), 12))
    for col, (M, N) in enumerate(sizes):
        sub = [r for r in rows if (r["M"], r["N"]) == (M, N)]
        ps = [r["p"] for r in sub]
        ax_s, ax_e, ax_t = axes[0][col], axes[1][col], axes[2][col]
        for key, label, marker in VERSIONS:
            s = speedups(sub, key)
            ax_s.plot(ps, s, marker=marker, label=label)
            ax_e.plot(ps, [v / p for v, p in zip(s, ps)], marker=marker, label=label)
        ax_s.plot(ps, ps, ":", color="gray", label="идеальное S = p")
        ax_e.axhline(1.0, color="gray", linestyle=":", label="идеальная E = 1")
        ax_s.set_title(f"{M} x {N}: ускорение S(p) = T(1) / T(p)")
        ax_e.set_title(f"{M} x {N}: эффективность E(p) = S(p) / p")
        ax_e.set_ylim(0, 1.3)
        for ax in (ax_s, ax_e):
            ax.set_xticks(ps)
            ax.set_xlabel("число процессов p")
            ax.grid(True, alpha=0.3)

        runs = [(r, key) for r in sub for key, _, _ in VERSIONS]
        labels = [
            f"p={r['p']}\n{'полн' if key == 'full' else 'упр'}" for r, key in runs
        ]
        share = np.array([r[key]["comm"] / r[key]["loop"] for r, key in runs])
        per_iter = np.array([1e3 * r[key]["iteration"] for r, key in runs])
        comm = per_iter * share
        compute = per_iter - comm
        ax_t.bar(range(len(runs)), compute, label="вычисления")
        ax_t.bar(range(len(runs)), comm, bottom=compute, label="обмены MPI")
        ax_t.set_xticks(range(len(runs)), labels, fontsize=7)
        ax_t.set_title(f"{M} x {N}: время одной итерации")
        ax_t.set_ylabel("время, мс")
        ax_t.grid(True, axis="y", alpha=0.3)
    for ax in axes[:, 0]:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORT / "scaling.png", dpi=130)
    plt.close(fig)


def save(rows):
    with open(REPORT / "raw_timings.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    with open(REPORT / "performance.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["M", "N", "p", "version", "iterations", "T_loop", "T_comm", "T_iter"]
        w.writerow(header + ["S", "E"])
        for M, N in dict.fromkeys((r["M"], r["N"]) for r in rows):
            sub = [r for r in rows if (r["M"], r["N"]) == (M, N)]
            for key, _, _ in VERSIONS:
                for r, s in zip(sub, speedups(sub, key)):
                    d = r[key]
                    w.writerow(
                        [M, N, r["p"], key, d["iterations"], d["loop"], d["comm"]]
                        + [d["iteration"], s, s / r["p"]]
                    )


def main():
    REPORT.mkdir(exist_ok=True)
    rows = []
    for M, N, iters, repeats in SIZES:
        for p in PROCS:
            r = run_worker(M, N, iters, repeats, p)
            rows.append(r)
            print(
                f"{M}x{N} p={p}: full = {1e3 * r['full']['iteration']:.3f} ms/iter "
                f"({r['full']['iterations']} it.), simple = "
                f"{1e3 * r['simple']['iteration']:.3f} ms/iter "
                f"({r['simple']['iterations']} it.), diff = {r['versions_diff']:.1e}",
                flush=True,
            )
    save(rows)
    plot(rows)
    print(f"Saved to {REPORT}")


if __name__ == "__main__":
    main()
