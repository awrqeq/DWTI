from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Inspect saved PCA/WPD stats pickle")
    p.add_argument("--path", type=str, required=True, help="Path to stats .pkl file")
    p.add_argument(
        "--ks",
        type=str,
        default="4,8,16,24,32,48,64",
        help="Comma-separated k list for tail energy ratio (default: 4,8,16,24,32,48,64)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    path = Path(args.path)
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open("rb") as f:
        d = pickle.load(f)

    print(f"Path: {path}")
    print(f"Keys: {sorted(d.keys())}")

    for k in [
        "dataset_name",
        "freq_repr",
        "wavelet",
        "level",
        "vector_length",
        "k_tail",
        "tail_range",
        "bands",
        "wpd_nodes",
        "wpd_mode",
    ]:
        if k in d:
            print(f"{k}: {d[k]}")

    if "eigvals" not in d:
        return

    eig = np.asarray(d["eigvals"], dtype=np.float64)
    eig = np.sort(eig)  # ascending
    total = float(np.sum(eig))
    print(f"eigvals: n={eig.size}, min={float(eig[0])}, max={float(eig[-1])}, sum={total}")

    try:
        ks = [int(x) for x in args.ks.split(",") if x.strip()]
    except ValueError as e:
        raise ValueError(f"Invalid --ks: {args.ks}") from e

    print("\nTail energy ratio (sum(eig[:k]) / sum(eig)):")
    for k in ks:
        k = max(1, min(int(k), eig.size))
        ratio = float(np.sum(eig[:k]) / (total + 1e-12))
        print(f"k={k:4d}  ratio={ratio:.6f}  eig[k-1]={float(eig[k-1]):.6e}")


if __name__ == "__main__":
    main()

