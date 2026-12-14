"""검증용 체크포인트 세 개의 층 호환성, 차원 선택 및 DB 중복 영향을 확인한다.

python3 check_embeddings.py <v0.1.0 압축 해제 경로> <새 CSV 경로>
CPU에서 배포본의 PyTorch·NumPy 환경을 사용한다. 학습이나 공식 테스트는 실행하지 않는다.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

TAGS = {
    "two_d_seed42": "기본 2D 시드42",
    "public": "공개 원본",
    "d6_128_seed42": "6층128 전용 시드42",
}
HEADER = [
    "모델",
    "질의 층",
    "DB 층",
    "차원",
    "조건",
    "질의 수",
    "DB 수",
    "R@10(%)",
    "R@100(%)",
    "선택별 R@10 표준편차",
    "선택별 R@100 표준편차",
]


def encode(package, manifest):
    import torch

    sys.path.insert(0, str(package.resolve()))
    try:
        import einops  # noqa: F401
    except ImportError:
        from functorch import einops as replacement

        sys.modules["einops"] = replacement
    import reproduce
    import pilot
    from model import ElasticProgres, collate
    from upstream_core import coords_to_graph

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    ids = manifest["gallery_ids"] + manifest["validation_query_ids"]
    graphs = [
        coords_to_graph(
            torch.tensor(np.loadtxt(package / "data/coords" / x), dtype=torch.float32)
        )
        for x in ids
    ]
    records = {x["id"]: x for x in reproduce.catalog()}
    for tag in TAGS:
        if tag == "public":
            model = ElasticProgres().eval()
            model.load_state_dict(pilot.load_weights(), strict=True)
            depths = (3, 4, 5, 6)
        else:
            model = reproduce.get_model(records[tag], "cpu")
            depths = (3, 6)
        chunks = {d: [] for d in depths}
        with torch.no_grad():
            for i in range(0, len(ids), 8):
                output = model(collate(graphs[i : i + 8], "cpu"), depths)
                for d in depths:
                    chunks[d].append(output[d].numpy())
        yield tag, {str(d): np.concatenate(parts) for d, parts in chunks.items()}


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def measure(scores, relevant, fast=False):
    if fast:
        top = np.argpartition(-scores, [9, 99], axis=1)[:, :100]
    else:
        top = np.argsort(-scores, axis=1, kind="stable")[:, :100]
    hits = np.take_along_axis(relevant, top, axis=1)
    totals = relevant.sum(1)
    return [(hits[:, :k].sum(1) / totals).mean() * 100 for k in (10, 100)]


def diagnostics(tag, raw, mf):
    gallery, queries, labels = (
        mf["gallery_ids"],
        mf["validation_query_ids"],
        mf["families"],
    )
    n = len(gallery)
    assert not set(queries).intersection(gallery)
    assert len(queries) == 100 and n == 4000
    truth = np.array([[labels[q] == labels[g] for g in gallery] for q in queries])
    train = set(mf["train_ids"])
    reduced = np.array([g not in train for g in gallery])
    common = truth[:, reduced].any(1)
    assert reduced.sum() == 3375 and common.sum() == 90
    all_q, all_g = np.ones(len(queries), bool), np.ones(n, bool)
    scopes = [
        ("전체", all_q, all_g),
        ("공통90", common, all_g),
        ("공통90·학습DB제외", common, reduced),
    ]
    # 각 모델과 깊이에 동일한 100개 부분집합을 적용한다. 1회 안에서는 비복원추출한다.
    random_cols = np.random.default_rng(20261213).random((100, 128)).argsort(1)[:, :32]
    for qd in sorted(raw):
        assert raw[qd].shape == (4100, 128)
        for gd in sorted({qd, "6"}):
            for dim in [32, 128]:
                identifier = [TAGS[tag], qd, gd, dim]
                q = unit(raw[qd][n:, :dim].astype(np.float64))
                g = unit(raw[gd][:n, :dim].astype(np.float64))
                scores = q @ g.T
                for name, mq, mg in scopes:
                    recall = measure(scores[mq][:, mg], truth[mq][:, mg])
                    yield [
                        *identifier,
                        name,
                        mq.sum(),
                        mg.sum(),
                        *np.round(recall, 6),
                        "",
                        "",
                    ]
                if qd == gd and dim == 32:
                    samples = []
                    for cols in random_cols:
                        z = unit(raw[qd][:, np.sort(cols)].astype(np.float64))
                        samples.append(measure(z[n:] @ z[:n].T, truth, fast=True))
                    yield [
                        *identifier,
                        "무작위32·100회 평균",
                        len(queries),
                        n,
                        *np.round(np.mean(samples, 0), 6),
                        *np.round(np.std(samples, 0, ddof=1), 6),
                    ]


def write_table(output, manifest, embeddings):
    rows = [r for tag, raw in embeddings for r in diagnostics(tag, raw, manifest)]
    with output.open("x", encoding="utf-8-sig", newline="") as h:
        writer = csv.writer(h)
        writer.writerow(HEADER)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("새 파일 경로를 지정하세요.")
    mf = json.loads(
        (args.package / "data/scale_manifest.json").read_text(encoding="utf-8")
    )
    write_table(args.output, mf, encode(args.package, mf))


if __name__ == "__main__":
    main()
