"""저장된 질의에서 Top-10 반환까지의 CPU 시간 비교. 인코더와 구조 정렬 제외."""

import csv
import platform
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def main():
    db, small, q, basis = [
        np.load(ROOT / f"{n}.npy") for n in ("db128", "db32", "query128", "basis")
    ]
    prefix = np.ascontiguousarray(unit(db[:, :32]))
    methods = ("128", "prefix32", "weight32")

    def run(mode, block):
        for start in range(0, len(q), block):
            batch = q[start : start + block]
            if mode == "128":
                v, bank = batch, db
            elif mode == "prefix32":
                v, bank = batch[:, :32], prefix
            else:
                v, bank = batch @ basis, small
            scores = unit(v) @ bank.T
            idx = np.argpartition(-scores, 9, axis=1)[:, :10]
            within = np.argsort(-np.take_along_axis(scores, idx, axis=1), axis=1)
            top = np.take_along_axis(idx, within, axis=1)
        return top

    rng = np.random.default_rng(20261213)
    print(platform.machine(), np.__version__)
    rows = []
    for block in (1, 100):
        for mode in methods:
            for _ in range(5):
                run(mode, block)
        for rep in range(50):
            for name in rng.permutation(methods).tolist():
                before = time.perf_counter_ns()
                run(name, block)
                elapsed = (time.perf_counter_ns() - before) / 1e6
                rows.append([block, rep, name, elapsed])
        for mode in methods:
            print(
                block,
                mode,
                np.percentile(
                    [r[3] for r in rows if r[0] == block and r[2] == mode], [25, 50, 75]
                ),
            )
    with (ROOT / "timings.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["batch", "repeat", "method", "ms_per_100_queries"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
