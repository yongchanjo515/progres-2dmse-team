"""같은 DW 시드에서 앞 32개와 100개씩 두 묶음의 임의 좌표를 비교."""

import csv
import io
import json
from zipfile import ZipFile

import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis"))
from embedding_study import SEED, recall, unit

ROOT = Path(__file__).resolve().parent


def main():
    m = json.loads((ROOT.parents[1] / "training/data/scale_manifest.json").read_bytes())
    qs, gs, f = m["validation_query_ids"], m["gallery_ids"], m["families"]
    y = np.array([[f[q] == f[g] for g in gs] for q in qs])
    cols = np.sort(
        np.random.default_rng(SEED).random((200, 128)).argsort(1)[:, :32], axis=1
    )
    assert (np.diff(cols, axis=1) > 0).all() and len(np.unique(cols, axis=0)) == 200
    rr = []
    pp = []
    for s in range(42, 47):
        with ZipFile(ROOT.parents[1] / f"results/DW_{s}.zip") as run:
            with np.load(io.BytesIO(run.read("out.npz")), allow_pickle=False) as raw:
                z = raw["3"].astype("float64")
        prefix = recall(z[:, :32], y)
        if s == 42:
            for idx in [np.arange(32), cols[0]]:
                t = unit(z[:, idx])
                u = unit(z[:, idx[::-1]])
                sims = t[4000:] @ t[:4000].T
                sims2 = u[4000:] @ u[:4000].T
                assert np.max(abs(sims - sims2)) < 1e-12
                r = np.argsort(-sims[0], kind="stable")
                d = gs.index("d2ja9a1")
                print(
                    "정답 d2ja9a1 순위",
                    list(r).index(d) + 1,
                    "점수",
                    sims[0, d],
                    "10위",
                    sims[0, r[9]],
                    "역순 최대오차",
                    abs(sims - sims2).max(),
                )
                np.testing.assert_allclose(
                    recall(z[:, idx], y), recall(z[:, idx[::-1]], y)
                )
        pp.append(prefix)
        rr.append(np.stack([recall(z[:, idx], y) for idx in cols]))
        print(
            s,
            prefix.mean(1),
            rr[-1][:100].mean((0, 2)),
            (rr[-1][:100].mean(2) > prefix.mean(1)).sum(0),
            flush=True,
        )
    r = np.stack(rr)
    p = np.stack(pp)
    for block in [r[:, :100], r[:, 100:], r]:
        print(
            "n",
            block.shape[1],
            "means",
            block.mean((0, 1, 3)),
            "wins",
            (block.mean((0, 3)) > p.mean((0, 2))).sum(0),
            "per seed",
            (block.mean((1, 3)) > p.mean(2)).sum(0),
        )
    np.testing.assert_allclose(
        r[:, :100].mean((0, 1, 3)), [41.4941317, 79.0964715], atol=1e-6, rtol=0
    )
    for j in range(2):
        dq = r[:, :100, j].mean((0, 1)) - p[:, j].mean(0)
        print(
            "상위 2개 상승폭", np.sort(dq)[-2:], "제외시 차이", np.sort(dq)[:-2].mean()
        )
        print(
            "effect quantiles",
            np.quantile(dq, [0, 0.25, 0.5, 0.75, 1]),
            "wins/ties/losses",
            sum(dq > 1e-6),
            sum(abs(dq) <= 1e-6),
            sum(dq < -1e-6),
        )
    with (ROOT / "무작위_재검증.csv").open("w", encoding="utf-8-sig", newline="") as h:
        w = csv.writer(h)
        w.writerow(
            [
                "학습 시드",
                "선택",
                "조합 번호",
                "R@10(%)",
                "R@100(%)",
                *[f"위치{i + 1}" for i in range(32)],
            ]
        )
        for i in range(5):
            w.writerow([42 + i, "앞 32", 0, *p[i].mean(1), *range(1, 33)])
            for j, idx in enumerate(cols):
                w.writerow(
                    [
                        42 + i,
                        "기존" if j < 100 else "추가",
                        j + 1,
                        *r[i, j].mean(1),
                        *(idx + 1),
                    ]
                )


if __name__ == "__main__":
    main()
