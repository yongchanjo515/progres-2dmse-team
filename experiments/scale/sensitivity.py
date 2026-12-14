"""탐색적 인접 차원 및 FP16 저장 영향. 모든 경우 검색 시 FP32를 사용한다."""

import numpy as np
from load_sets import assemble
from run import setup, rank, norm, dump, OUT


def main():
    s40, s95, cath, sq, cq = assemble()
    basis = setup()
    m = {x: i for i, x in enumerate(s95[0])}
    sq95 = np.array([m[i] for i in s40[0][sq]])
    answer = []
    for tag, db, ix in [
        ("scope40", s40, sq),
        ("scope95", s95, sq95),
        ("cath40", cath, cq),
    ]:
        x = norm(db[2])
        f = np.unique(db[1], return_inverse=True)[1]
        totals = (f[ix, None] == f[None, :]).sum(1) - 1
        ref = None
        for d, half in [
            (128, False),
            (27, False),
            (28, False),
            (29, False),
            (30, False),
            (31, False),
            (32, False),
            (32, True),
        ]:
            X = x if d == 128 else norm(x @ basis[:, :d])
            q = X[ix]
            if half:
                X = norm(X.astype("float16").astype("float32"))
            score = q @ X.T
            score[np.arange(len(ix)), ix] = -np.inf
            order = rank(score)
            if ref is None:
                ref = order
            hits = f[order] == f[ix, None]
            overlap = np.array(
                [len(set(a[:10]) & set(b[:10])) for a, b in zip(order, ref)]
            )
            vals = [100 * (hits[:, :k].sum(1) / totals).mean() for k in [10, 100]]
            answer.append(
                [
                    tag,
                    d,
                    "fp16" if half else "fp32",
                    *vals,
                    10 * overlap.mean(),
                    int((overlap == 10).sum()),
                ]
            )
    OUT.mkdir(exist_ok=True)
    dump(
        "sensitivity.csv",
        [
            "database",
            "d",
            "storage_after_projection",
            "R10",
            "R100",
            "overlap10",
            "same_sets",
        ],
        answer,
    )


if __name__ == "__main__":
    main()
