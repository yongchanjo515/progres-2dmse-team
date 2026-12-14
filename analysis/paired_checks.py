"""비중첩 좌표 비교, 깊이 간 DB 호환성, 질의별 변화. 새 학습 없이 결과 ZIP만 읽는다."""

import io
import json
from zipfile import ZipFile

import numpy as np
from analyze_job import ROOT, TRAINING, OUTPUT, METHODS, SEEDS, SEED, intervals, save
from embedding_study import recall


def main():
    OUTPUT.mkdir(exist_ok=True)
    mf = json.loads((TRAINING / "data/scale_manifest.json").read_bytes())
    q, g, f = mf["validation_query_ids"], mf["gallery_ids"], mf["families"]
    labs = np.array([f[x] for x in q])
    truth = labs[:, None] == np.array([f[x] for x in g])[None, :]
    family, ix = np.unique(labs, return_inverse=True)
    n = len(family)
    hist = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=20000)[
        :, ix
    ]
    w = hist / hist.sum(axis=1, keepdims=True)
    cols = (
        np.sort(
            np.random.default_rng(SEED).random((100, 96)).argsort(axis=1)[:, :32],
            axis=1,
        )
        + 32
    )
    home = OUTPUT
    header = [
        "평균차(%p)",
        "시드 SD",
        "시드95 하한",
        "시드95 상한",
        "family95 하한",
        "family95 상한",
        "개선 시드 수",
        *SEEDS,
    ]
    conditions = {}
    mixed = []
    scope = [("F", 6), ("W", 6), ("M", 6), ("D", 3), ("DW", 3), ("D", 6), ("DW", 6)]
    for method in METHODS:
        paired = []
        for seed in SEEDS:
            with ZipFile(ROOT / "results" / f"{method}_{seed}.zip") as z:
                with np.load(io.BytesIO(z.read("out.npz")), allow_pickle=False) as raw:
                    top, bottom = [raw[str(i)].astype("float64") for i in (3, 6)]
            alt = np.concatenate((bottom[: len(g)], top[len(g) :]))
            paired.append(
                [
                    [recall(x[:, :d], truth) for x in (top, alt, bottom)]
                    for d in [32, 128]
                ]
            )
            for depth, x in [(3, top), (6, bottom)]:
                if (method, depth) in scope:
                    samples = np.mean(
                        [recall(x[:, choice], truth) for choice in cols], axis=0
                    )
                    conditions.setdefault((method, depth), []).append(
                        recall(x[:, :32], truth) - samples
                    )
        r = np.array(paired)
        print(method, r[:, 0, :, 0].mean(axis=(0, 2)), flush=True)
        for di, d in enumerate([32, 128]):
            for ki, k in enumerate([10, 100]):
                shallow, cross, deep = r[:, di, :, ki].transpose(1, 0, 2)
                mixed.append(
                    [
                        method,
                        d,
                        k,
                        shallow.mean(),
                        cross.mean(),
                        deep.mean(),
                        *intervals(cross - shallow, w),
                    ]
                )
    save(
        home / "인덱스공유.csv",
        ["모델", "차원", "K", "3→3", "3→6", "6→6", *header],
        mixed,
    )
    diffs = []
    for name, depth in scope:
        conditions[name, depth] = np.array(conditions[name, depth])
        for ki, k in enumerate([10, 100]):
            diffs.append(
                [name, depth, k, *intervals(conditions[name, depth][:, ki], w)]
            )
    for left, right, depth in [
        ("DW", "D", 3),
        ("DW", "D", 6),
        ("W", "F", 6),
        ("M", "W", 6),
        ("M", "F", 6),
    ]:
        for ki, k in enumerate([10, 100]):
            delta = conditions[left, depth][:, ki] - conditions[right, depth][:, ki]
            diffs.append([left + "-" + right, depth, k, *intervals(delta, w)])
    save(home / "비중첩비교.csv", ["모델 또는 차이", "층", "K", *header], diffs)


if __name__ == "__main__":
    main()
