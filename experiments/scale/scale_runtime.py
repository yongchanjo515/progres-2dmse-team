"""같은 질의 100개와 SCOPe95에서 추출한 중첩 DB. 두 NumPy 환경에서 동일 코드 실행."""

import argparse
import csv
import os
import platform
from pathlib import Path
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
SEED = 20261213
SIZES = (4000, 15000, 35000)
CACHE = ROOT / "data/speed_inputs.npz"


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def prepare():
    from load_sets import load, split

    ids, _, x, _ = load("scope95")
    idx = {q: i for i, q in enumerate(ids)}
    ids_q = list(split("test_unseen_sid"))[:100]
    qi = np.array([idx[q] for q in ids_q])
    db = np.random.default_rng(SEED).permutation(np.setdiff1d(np.arange(len(ids)), qi))[
        : max(SIZES)
    ]
    assert len(db) == max(SIZES) and not set(qi) & set(db)
    np.savez(CACHE, db=unit(x[db]), q=x[qi])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    a = parser.parse_args()
    if a.prepare:
        prepare()
    data = np.load(CACHE)
    basis = np.load(ROOT / "basis.npy")
    query = data["q"]
    big = data["db"]
    reduced = unit(big @ basis)
    rng = np.random.default_rng(SEED)
    raw = []
    for batch in (1, 100):
        tasks = [(size, width) for size in SIZES for width in [32, 128]]
        for rep in range(-5, 30):
            for tid in rng.permutation(len(tasks)):
                size, width = tasks[tid]
                bank = (reduced if width == 32 else big)[:size]
                t = time.perf_counter_ns()
                for pos in range(0, len(query), batch):
                    q = query[pos : pos + batch]
                    u = unit(q @ basis if width == 32 else q)
                    scores = u @ bank.T
                    idx = np.argpartition(-scores, 9, axis=1)[:, :10]
                    np.take_along_axis(
                        idx,
                        np.argsort(-np.take_along_axis(scores, idx, axis=1), axis=1),
                        axis=1,
                    )
                elapsed = (time.perf_counter_ns() - t) / 1e6
                if rep >= 0:
                    raw.append([batch, size, width, rep, elapsed])
        for size in SIZES:
            a, b = [
                np.array([v[-1] for v in raw if v[:3] == [batch, size, dim]])
                for dim in (128, 32)
            ]
            print(
                np.__version__,
                batch,
                size,
                np.round(
                    [
                        np.median(a),
                        np.median(b),
                        *np.percentile(100 * (1 - b / a), [25, 50, 75]),
                    ],
                    3,
                ),
                int((a > b).sum()),
                flush=True,
            )
    path = ROOT / "results" / ("nested_" + np.__version__ + ".csv")
    with path.open("w", encoding="utf-8-sig", newline="") as h:
        w = csv.writer(h)
        w.writerow(
            [
                "batch",
                "size",
                "width",
                "round",
                "ms_per_100",
                "python",
                "numpy",
                "openblas_threads",
                "veclib_max",
            ]
        )
        for row in raw:
            w.writerow(
                [
                    *row,
                    platform.python_version(),
                    np.__version__,
                    os.getenv("OPENBLAS_NUM_THREADS"),
                    os.getenv("VECLIB_MAXIMUM_THREADS"),
                ]
            )


if __name__ == "__main__":
    main()
