"""GPU 없이 DW 시드 42의 3층 저장 벡터로 실제 후보 순위와 무작위 대조를 재계산한다."""

import csv
import json
from pathlib import Path

import numpy as np

from analysis.embedding_study import SEED, recall, unit

ROOT = Path(__file__).resolve().parent


def main():
    mf = json.loads((ROOT / "training/data/scale_manifest.json").read_bytes())
    db, queries, family = mf["gallery_ids"], mf["validation_query_ids"], mf["families"]
    with np.load(ROOT / "example/DW42_layer3.npz", allow_pickle=False) as saved:
        x = saved["vectors"].astype(np.float64)
    n = len(db)
    assert x.shape == (n + len(queries), 128)
    targets = np.array([[family[q] == family[g] for g in db] for q in queries])
    assert not set(db).intersection(queries) and targets.any(1).all()

    # 공식 분석과 같은 100개 순열. 한 행에서 32개를 고를 때 중복은 없다.
    random_cols = np.sort(
        np.random.default_rng(SEED).random((100, 128)).argsort(1)[:, :32], axis=1
    )
    prefix = np.arange(32)
    print("모델 DW, 시드 42, 3층 저장 배열", x.shape)
    print("첫 무작위 조합 (1부터 시작)", (random_cols[0] + 1).tolist())
    print("첫 질의", queries[0], "DB 정답 수", targets[0].sum())
    examples = []
    for name, cols in [
        ("전체128", np.arange(128)),
        ("앞32", prefix),
        ("무작위1", random_cols[0]),
    ]:
        # 동일한 좌표 집합을 DB와 질의 모두에 적용한 뒤 행별 L2 정규화.
        v = unit(x[:, cols])
        gallery, query = v[:n], v[n:]
        # 정규화한 벡터의 내적은 코사인 유사도. 동점은 DB 순서를 유지한다.
        scores = query @ gallery.T
        order = np.argsort(-scores, axis=1, kind="stable")
        hits = np.take_along_axis(targets, order[:, :10], axis=1).sum(axis=1)
        r10 = hits / targets.sum(axis=1)
        np.testing.assert_allclose(r10 * 100, recall(x[:, cols], targets)[0], atol=1e-7)
        print(
            f"{name:8} 첫 질의 {hits[0]}/{targets[0].sum()} ({r10[0]:.1%}), 전체 평균 {100 * r10.mean():.4f}%"
        )
        for rank, j in enumerate(order[0, :10], 1):
            examples.append(
                [
                    name,
                    queries[0],
                    family[queries[0]],
                    rank,
                    db[j],
                    family[db[j]],
                    round(scores[0, j], 8),
                    int(targets[0, j]),
                ]
            )
    random_scores = np.array(
        [recall(x[:, cols], targets)[0].mean() for cols in random_cols]
    )
    prefix_score = recall(x[:, prefix], targets)[0].mean()
    print(
        f"100개 조합 평균 {random_scores.mean():.4f}%, 앞 32개보다 높은 조합 수 {(random_scores > prefix_score).sum()}/100"
    )
    np.testing.assert_allclose(
        [prefix_score, random_scores.mean()], [40.482405, 41.359303], atol=1e-5, rtol=0
    )
    out = ROOT / "generated"
    out.mkdir(exist_ok=True)
    with (out / "example_top10.csv").open("w", encoding="utf-8-sig", newline="") as h:
        table = csv.writer(h)
        table.writerow(
            [
                "선택",
                "질의",
                "질의 family",
                "순위",
                "후보",
                "후보 family",
                "유사도",
                "정답",
            ]
        )
        table.writerows(examples)
    with (out / "random_32.csv").open("w", encoding="utf-8-sig", newline="") as h:
        table = csv.writer(h)
        table.writerow(["조합 번호", "R10(%)", *[f"좌표{i + 1}" for i in range(32)]])
        for i, (val, cols) in enumerate(zip(random_scores, random_cols), 1):
            table.writerow([i, round(val, 7), *(cols + 1)])


if __name__ == "__main__":
    main()
