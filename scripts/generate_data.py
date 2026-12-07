#!/usr/bin/env python3
"""
Генерация in.dat, AData.dat, bData.dat: b = A x_true + шум, x_true[i] = sin(2 pi i / N).
python scripts/generate_data.py --M 1000 --N 500 --out data
"""

import argparse
import os

import numpy as np


def make_system(M, N, seed=42, noise=0.01):
    """Возвращает (A, b, x_true); noise — уровень шума относительно ||A x_true||."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((M, N))
    x_true = np.sin(2 * np.pi * np.arange(N) / N)
    b_exact = A @ x_true
    b = b_exact + noise * np.linalg.norm(b_exact) / np.sqrt(M) * rng.standard_normal(M)
    return A, b, x_true


def write_system(A, b, output_dir):
    M, N = A.shape
    os.makedirs(output_dir, exist_ok=True)
    np.savetxt(os.path.join(output_dir, "AData.dat"), A.reshape(-1), fmt="%.17g")
    np.savetxt(os.path.join(output_dir, "bData.dat"), b, fmt="%.17g")
    with open(os.path.join(output_dir, "in.dat"), "w") as f:
        f.write(f"{N}\n{M}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Генерация тестовых данных")
    parser.add_argument("--M", type=int, default=1000, help="число уравнений (строк A)")
    parser.add_argument(
        "--N", type=int, default=500, help="число неизвестных (столбцов A)"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--noise", type=float, default=0.01, help="относительный шум в b"
    )
    parser.add_argument(
        "--out", required=True, help="каталог для файлов (перезаписываются)"
    )
    args = parser.parse_args()
    A, b, _ = make_system(args.M, args.N, args.seed, args.noise)
    write_system(A, b, args.out)
    print(f"Generated M={args.M}, N={args.N} in {args.out}")
