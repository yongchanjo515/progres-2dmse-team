"""동일 질의의 단건·일괄 검색 CPU 시간. 원벡터 입력부터 정렬된 후보 10개까지."""

import json
import platform
from time import perf_counter_ns

import numpy as np
from load_sets import SEED, assemble, ROOT
from run import dump, norm, OUT


def bench(name, x, qi, basis, raw, rows):
    q = np.ascontiguousarray(x[qi])
    banks = {
        "original": np.ascontiguousarray(norm(x)),
        "weight32": np.ascontiguousarray(norm(x @ basis)),
    }

    def run(method, batch):
        db = banks[method]
        top = np.empty((len(q), 10), dtype=np.int64)
        for offset in range(0, len(q), batch):
            part = slice(offset, offset + batch)
            v = q[part]
            u = norm(v @ basis if method == "weight32" else v)
            score = u @ db.T
            score[np.arange(len(v)), qi[part]] = -np.inf
            idx = np.argpartition(-score, 9, axis=1)[:, :10]
            order = np.argsort(-np.take_along_axis(score, idx, axis=1), axis=1)
            top[part] = np.take_along_axis(idx, order, axis=1)
        return top

    rng = np.random.default_rng(SEED)
    for batch in (1, 100):
        for method in banks:
            for _ in range(5):
                top = run(method, batch)
                assert not np.any(top == qi[:, None])
        for i in range(40):
            for method in rng.permutation(list(banks)).tolist():
                t = perf_counter_ns()
                run(method, batch)
                ms = (perf_counter_ns() - t) / 1e6
                raw.append([name, batch, i, method, ms])
        times = {
            m: np.array([r[-1] for r in raw if r[:2] == [name, batch] and r[3] == m])
            for m in banks
        }
        a = times["original"]
        b = times["weight32"]
        comp = np.percentile(100 * (1 - b / a), [25, 50, 75])
        line = [
            name,
            len(x),
            batch,
            *np.percentile(a, [25, 50, 75]),
            *np.percentile(b, [25, 50, 75]),
            *comp,
            int((b < a).sum()),
        ]
        rows.append(line)
        print(
            name,
            batch,
            "ms",
            round(line[4], 3),
            round(line[7], 3),
            "paired gain pct",
            comp,
            flush=True,
        )


def main():
    s40, s95, cath, sq, cq = assemble()
    basis = np.load(ROOT / "basis.npy")
    ix = {s: i for i, s in enumerate(s95[0])}
    sq95 = np.array([ix[i] for i in s40[0][sq]])
    rows, raw = [], []
    OUT.mkdir(exist_ok=True)
    for name, x, idx in [
        ("scope40", s40[2], sq),
        ("cath40", cath[2], cq),
        ("scope95", s95[2], sq95),
    ]:
        bench(name, x, idx[:100], basis, raw, rows)
    dump("speed_runs.csv", ["database", "batch", "repeat", "method", "ms_per_100"], raw)
    dump(
        "speed.csv",
        [
            "database",
            "size",
            "batch",
            "orig_q25",
            "orig_median",
            "orig_q75",
            "weight_q25",
            "weight_median",
            "weight_q75",
            "gain_q25_pct",
            "gain_median_pct",
            "gain_q75_pct",
            "faster_of_40",
        ],
        rows,
    )
    (OUT / "system.json").write_text(
        json.dumps(
            {
                "arch": platform.machine(),
                "python": platform.python_version(),
                "numpy": np.__version__,
            }
        )
    )


if __name__ == "__main__":
    main()
