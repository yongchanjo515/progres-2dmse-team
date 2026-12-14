"""검증 임베딩의 차원 절단 및 중복 진단. 외부 통신과 모델 업데이트를 하지 않는다."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


SEED = 20261213
DIMS = (8, 16, 32, 64, 96, 128)


def unit(z):
    n = np.linalg.norm(z, axis=1, keepdims=True)
    assert np.all(n > 0)
    return z / n


def recall(z, truth):
    n = truth.shape[1]
    z = unit(z)
    scores = z[n:] @ z[:n].T
    # 경계에서 동점이 생기는 질의만 원래 DB 순서로 다시 정렬한다.
    idx = np.argpartition(-scores, [9, 10, 99, 100], axis=1)
    at = np.take_along_axis(scores, idx[:, [9, 10, 99, 100]], axis=1)
    ties = (at[:, 0] == at[:, 1]) | (at[:, 2] == at[:, 3])
    if np.any(ties):
        idx[ties] = np.argsort(-scores[ties], axis=1, kind="stable")
    hits = np.take_along_axis(truth, idx[:, :100], axis=1)
    return 100 * np.array([hits[:, :k].sum(1) / truth.sum(1) for k in [10, 100]])


def predict_rest(z, keep, n, permutation=None):
    """DB에서만 최소제곱 추정. 질의에서는 정규화한 32차원으로 나머지 96개를 예측."""
    x = unit(z[:, keep])
    y = np.delete(z, keep, axis=1)
    x -= x[:n].mean(axis=0)
    y -= y[:n].mean(axis=0)
    ytrain = y[:n] if permutation is None else y[permutation]
    coef = np.linalg.lstsq(x[:n], ytrain, rcond=None)[0]
    err = np.sum((x[n:] @ coef - y[n:]) ** 2)
    return 100 * (1 - err / np.sum(y[n:] ** 2))


def spectrum(gallery):
    z = gallery - gallery.mean(0)
    cov = z.T @ z / (len(z) - 1)
    eig = np.maximum(np.linalg.eigvalsh(cov)[::-1], 0)
    p = eig / eig.sum()
    cumulative = np.cumsum(p)
    cor = np.corrcoef(z, rowvar=False)
    rms = np.sqrt((cor[np.triu_indices(len(cor), 1)] ** 2).mean())
    return [
        1 / (p @ p),
        100 * cumulative[31],
        np.searchsorted(cumulative, 0.90) + 1,
        np.searchsorted(cumulative, 0.95) + 1,
        rms,
    ]


def covariance_diagnostic(tag, depth, raw, n, cols):
    z = unit(raw)
    rng = np.random.default_rng(SEED)
    stats = spectrum(z[:n])
    null = spectrum(rng.permuted(z[:n], axis=0))
    front = np.arange(32)
    prefix_r2 = predict_rest(z, front, n)
    reverse_r2 = predict_rest(z, np.arange(96, 128), n)
    shuffled = [predict_rest(z, front, n, rng.permutation(n)) for _ in range(20)]
    random_scores = [predict_rest(z, c[:32], n) for c in cols]
    return [
        tag,
        depth,
        *stats,
        null[0],
        null[-1],
        prefix_r2,
        reverse_r2,
        np.mean(random_scores),
        np.std(random_scores, ddof=1),
        np.mean(shuffled),
    ]


def dimension_curves(tag, depth, z, truth, cols, weights):
    for d in DIMS:
        prefix = recall(z[:, :d], truth)
        tail = recall(z[:, -d:], truth)
        if d == 128:
            samples = prefix[None, :]
        else:
            samples = np.array([recall(z[:, np.sort(c[:d])], truth) for c in cols])
        average = samples.mean(0)
        difference = prefix - average
        interval = np.percentile(weights @ difference.T, [2.5, 97.5], axis=0)
        for j, k in enumerate([10, 100]):
            means = samples[:, j].mean(1)
            yield [
                tag,
                depth,
                d,
                k,
                prefix[j].mean(),
                tail[j].mean(),
                average[j].mean(),
                means.std(ddof=1) if len(means) > 1 else 0.0,
                difference[j].mean(),
                *interval[:, j],
                int((means > prefix[j].mean()).sum()),
                len(means),
            ]


def write_csv(path, header, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as h:
        writer = csv.writer(h)
        writer.writerow(header)
        for row in rows:
            assert len(row) == len(header)
            writer.writerow(
                [
                    round(float(x), 6) if isinstance(x, (float, np.floating)) else x
                    for x in row
                ]
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--draws", type=int, default=100)
    p.add_argument("embeddings", nargs="+", help="모델명=파일.npz 형식")
    args = p.parse_args()
    mf = json.loads(args.manifest.read_text(encoding="utf-8"))
    q, g, f = mf["validation_query_ids"], mf["gallery_ids"], mf["families"]
    assert len(g) == 4000 and len(q) == 100 and not set(g).intersection(q)
    truth = np.array([[f[x] == f[y] for y in g] for x in q])
    assert truth.any(1).all() and args.draws > 0
    cols = np.random.default_rng(SEED).random((args.draws, 128)).argsort(1)
    groups, ix = np.unique([f[x] for x in q], return_inverse=True)
    n = len(groups)
    samples = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=20000)[
        :, ix
    ]
    weights = samples / samples.sum(1, keepdims=True)
    details, curves = [], []
    args.out.mkdir(parents=True, exist_ok=False)
    for item in args.embeddings:
        tag, source = item.split("=", 1)
        with np.load(source, allow_pickle=False) as arrays:
            for depth in (3, 6):
                z = arrays[str(depth)].astype(np.float64)
                assert z.shape == (len(g) + len(q), 128) and np.isfinite(z).all()
                details.append(covariance_diagnostic(tag, depth, z, len(g), cols))
                print(tag, depth, np.round(details[-1][2:], 3), flush=True)
                curves.extend(dimension_curves(tag, depth, z, truth, cols, weights))
    write_csv(
        args.out / "중복진단.csv",
        [
            "모델",
            "층",
            "분산 참여비",
            "주성분32 설명률(%)",
            "90% 주성분 수",
            "95% 주성분 수",
            "상관계수 RMS",
            "열별 섞기 참여비",
            "열별 섞기 상관 RMS",
            "앞32로 나머지 예측 R²(%)",
            "뒤32로 나머지 예측 R²(%)",
            "무작위32 예측 R² 평균(%)",
            "무작위32 예측 R² SD(%p)",
            "대응 섞기 예측 R² 평균(%)",
        ],
        details,
    )
    write_csv(
        args.out / "차원별검색.csv",
        [
            "모델",
            "층",
            "차원",
            "K",
            "앞부분(%)",
            "뒷부분(%)",
            "무작위 평균(%)",
            "무작위 SD(%p)",
            "앞-무작위(%p)",
            "family 95% 하한",
            "family 95% 상한",
            "앞보다 나은 집합 수",
            "선택 수",
        ],
        curves,
    )


if __name__ == "__main__":
    main()
