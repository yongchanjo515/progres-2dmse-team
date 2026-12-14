"""같은 가족 구조 검색에서 길이 편향을 확인하는 사후 분석."""

import io
import json
from zipfile import ZipFile
import numpy as np
from structural import ROOT, csvout, prefix, METHODS


def main():
    mf = json.loads((ROOT / "training/data/scale_manifest.json").read_bytes())
    qs, gs = mf["validation_query_ids"], mf["gallery_ids"]
    ids = gs + qs
    n = len(gs)
    labels = np.array([mf["families"][s] for s in ids])
    folds = prefix(labels, 2)
    size = np.array([mf["nres"][s] for s in ids])
    diff = np.abs(size[n:, None] - size[None, :n])
    pos = labels[n:, None] == labels[None, :n]
    neg = folds[n:, None] != folds[None, :n]
    near = pos & (diff <= 5)
    far = pos & (diff >= 20)
    common = (near.sum(1) > 0) & (far.sum(1) > 0)
    # 질의의 길이와 ±5 잔기 이내인 DB에서만 검색하는 조건
    pool = diff <= 5
    eligible = (near.sum(1) > 0) & (pool.sum(1) >= 10)
    counts = np.where(eligible, near.sum(1), 1)
    # 질의별로 정답과 그 정답과 길이가 완전히 같은 타 fold 후보를 비교
    pairs = []
    for i, j in zip(*np.where(pos)):
        others = np.where(neg[i] & (size[:n] == size[j]))[0]
        if len(others):
            pairs.append((i, j, others))
    den = np.bincount([i for i, j, o in pairs], minlength=len(qs))
    print(
        "common",
        sum(common),
        "matched",
        sum(eligible),
        "pairs",
        len(pairs),
        "queries",
        sum(den > 0),
    )
    names, ix = np.unique(folds[n:], return_inverse=True)
    w = np.random.default_rng(20261213).multinomial(
        len(names), np.full(len(names), 1 / len(names)), size=20000
    )[:, ix]
    data = {}
    for m in METHODS:
        for s in range(42, 47):
            with ZipFile(ROOT / f"results/{m}_{s}.zip") as z:
                with np.load(io.BytesIO(z.read("out.npz"))) as raw:
                    for layer in [3, 6]:
                        for d in [32, 128]:
                            x = raw[str(layer)][:, :d].astype(float)
                            x = x / np.linalg.norm(x, axis=1, keepdims=True)
                            scores = x[n:] @ x[:n].T
                            rank = np.argsort(-scores, axis=1, kind="stable")[:, :10]
                            temp = np.full_like(scores, -np.inf)
                            temp[pool] = scores[pool]
                            order = np.argsort(-temp, axis=1, kind="stable")[:, :10]

                            def rate(target):
                                return np.take_along_axis(target, rank, axis=1).sum(
                                    1
                                ) / np.maximum(1, target.sum(1))

                            hit = (
                                np.take_along_axis(near, order, axis=1).sum(1) / counts
                            )
                            wins = np.zeros(len(qs))
                            for i, j, others in pairs:
                                a = scores[i, j] - scores[i, others]
                                wins[i] += np.mean((a > 0) + 0.5 * (a == 0))
                            for metric, val in [
                                ("length_pool", hit),
                                ("equal_length_win", wins / np.maximum(den, 1)),
                                ("near", rate(near)),
                                ("far", rate(far)),
                                ("far_minus_near", rate(far) - rate(near)),
                            ]:
                                data.setdefault((m, layer, d, metric), []).append(
                                    100 * val
                                )
    rows = []
    for d in [32, 128]:
        for name, mask in [
            ("length_pool", eligible),
            ("equal_length_win", den > 0),
            ("near", common),
            ("far", common),
            ("far_minus_near", common),
        ]:
            for group, valid in [
                ("all", mask),
                ("nonzero", mask & ~np.char.endswith(labels[n:], ".0")),
            ]:
                for m, lid, r, layer in [
                    ("DW", 3, "W", 3),
                    ("D", 3, "F", 3),
                    ("DW", 3, "D", 3),
                    ("DW", 3, "DW", 6),
                    ("DW", 3, "F", 3),
                ]:
                    a, b = [
                        np.stack(data[method, depth, d, name])[:, valid]
                        for method, depth in [(m, lid), (r, layer)]
                    ]
                    delta = a - b
                    vals = delta.mean(1)
                    ww = w[:, valid]
                    nn = ww.sum(1) > 0
                    lo, hi = np.percentile(
                        (ww[nn] @ delta.mean(0)) / ww[nn].sum(1), [2.5, 97.5]
                    )
                    row = dict(
                        dim=d,
                        metric=name,
                        subset=group,
                        comparison=f"{m}{lid}-{r}{layer}",
                        n=sum(valid),
                        folds=len(set(ix[valid])),
                        A=a.mean(),
                        B=b.mean(),
                        diff=delta.mean(),
                        lo=lo,
                        hi=hi,
                        wins=sum(vals > 0),
                    )
                    rows.append(row)
    csvout("length_checks.csv", rows)


if __name__ == "__main__":
    main()
