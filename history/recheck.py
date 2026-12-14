"""배포 ZIP에서 검증 질의의 짝지은 차이와 민감도 표를 재집계한다.

사용법: python3 history/recheck.py [새 출력 CSV 경로]
기존 프로젝트 의존성 NumPy를 사용한다. 모델을 실행하거나 새로 학습하지 않는다.
"""

import csv
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np


ROOT = Path(__file__).resolve().parent
KS = [1, 5, 10, 20, 50, 100]
OUTPUTS = [(6, 128), (6, 32), (3, 128), (3, 32)]
SEEDS = list(range(42, 47))
PUBLIC = "공개 원본"
BASIC = "기본 2D"
HEAD = "분리 헤드×2"
KD = "분리 헤드×2+증류0.65"
WEIGHT = "공유 헤드×2"


def method(record):
    if "alias" in record:
        return BASIC if record["alias"] == "two_d" else record["alias"]
    # 공유 헤드 2배의 첫 시드는 이전 실험의 동일 조건을 재사용했다.
    modes = {
        "two_d_depth36_deepweight2": WEIGHT,
        "two_d_depth36_shared2control": WEIGHT,
        "two_d_depth36_deephead2": HEAD,
        "two_d_specialist32_w0p65": KD,
        "two_d_specialist32_w0p5": "분리 헤드×2+증류0.5",
        "two_d_specialist32_w0p75": "분리 헤드×2+증류0.75",
    }
    return modes.get(record["mode"], record["mode"])


def check_loss_log(record, evidence):
    path = record["evidence_dir"] + "/training_" + record["mode"] + ".json"
    rows = json.loads(evidence.read(path))
    assert len(rows) == record["steps"] == 3000
    keys = {f"{d}_{dim}" for d, dim in record["training_settings"]}
    possible = {f"{d}_{dim}" for d, dim in OUTPUTS}
    errors = []
    for step, row in enumerate(rows, 1):
        assert row["step"] == step and possible.intersection(row) == keys
        assert np.isfinite(row["gradient_norm"])
        task = sum(row[key] for key in keys) / len(keys)
        if "deep_multiplier" in row:
            task += (row["deep_multiplier"] - 1) * (row["6_128"] + row["6_32"]) / 4
        if "prefix_multiplier" in row:
            task += (row["prefix_multiplier"] - 1) * row["6_32"] / 2
        assert abs(task - row["task_loss"]) < 2e-6
        total = task + row.get("specialist_distill_weight", 0) * row.get(
            "specialist_distill_loss", 0
        )
        error = abs(total - row["loss"])
        assert error < 2e-6
        errors.append(error)
    return max(errors)


def load_results(repo, evidence):
    mf = json.loads(repo.read("data/scale_manifest.json"))
    records = json.loads(repo.read("manifests/checkpoints.json"))
    queries, gallery = mf["validation_query_ids"], mf["gallery_ids"]
    labels = mf["families"]
    counts = Counter(labels[x] for x in gallery)
    families = np.array([labels[x] for x in queries])
    positives = np.array([counts[f] for f in families])
    assert len(set(queries)) == 100 and len(set(gallery)) == 4000
    assert min(positives) > 0 and not set(queries) & (
        set(gallery) | set(mf["train_ids"])
    )
    assert len(records) == 59
    print(
        "손실 재구성 최대 절대오차",
        max(check_loss_log(rec, evidence) for rec in records),
    )
    results, streams = defaultdict(dict), defaultdict(set)
    records.append(
        dict(
            queries="evidence/runs/depth3_controls_seed42_001/queries_pretrained_no_training.csv",
            seed=0,
            mode="pretrained_no_training",
            alias=PUBLIC,
        )
    )
    for rec in records:
        if rec["seed"]:
            resource = json.loads(
                evidence.read(rec["evidence_dir"] + "/training_resources.json")
            )
            (run,) = (x for x in resource if x["mode"] == rec["mode"])
            assert run["steps"] == 3000
            streams[rec["seed"]].add(
                (run["batch_id_trace_sha256"], run["cpu_rng_end_sha256"])
            )
        table = defaultdict(list)
        raw = evidence.read(rec["queries"]).decode("utf-8-sig")
        for row in csv.DictReader(io.StringIO(raw)):
            key = int(row["depth"]), int(row["dimension"]), int(row["k"])
            i = len(table[key])
            assert row["method"] == rec["mode"] and row["query"] == queries[i]
            assert (
                row["family"] == families[i]
                and int(row["relevant_in_gallery"]) == positives[i]
            )
            table[key].append(float(row["recall"]))
        assert len(table) == len(OUTPUTS) * len(KS)
        for d, dim in OUTPUTS:
            values = np.array([table[d, dim, k] for k in KS])
            assert values.shape == (len(KS), len(queries))
            hits = np.rint(values * positives)
            assert np.allclose(hits / positives, values, atol=1e-7, rtol=0)
            assert np.all(
                (hits >= 0) & (hits <= np.minimum(positives, np.array(KS)[:, None]))
            )
            assert np.all(
                (np.diff(hits, axis=0) >= 0)
                & (np.diff(hits, axis=0) <= np.diff(KS)[:, None])
            )
            group = results[method(rec), d, dim]
            assert rec["seed"] not in group
            group[rec["seed"]] = hits / positives * 100
    assert sorted(streams) == SEEDS and all(len(s) == 1 for s in streams.values())
    train_fam = {labels[x] for x in mf["train_ids"]}
    seen = np.array([f in train_fam for f in families])
    zero = np.char.endswith(families, ".0")
    subsets = {
        "전체": np.ones(len(queries), bool),
        ".0 제외": ~zero,
        ".0만": zero,
        "미세조정에 등장": seen,
        "미세조정에 미등장": ~seen,
        "정답 10개 이하": positives <= 10,
        "정답 10개 초과": positives > 10,
    }
    print(
        "질의 결과 확인",
        len(records) * len(KS) * len(OUTPUTS) * len(queries),
        "행 (공개 원본 포함)",
    )
    print("R@10 가능한 최대 평균", np.minimum(1, 10 / positives).mean() * 100)
    return results, families, subsets


def comparisons():
    for d, dim in OUTPUTS:
        specialist = f"d{d}_{dim}"
        for a, b in [
            (BASIC, specialist),
            (HEAD, WEIGHT),
            (KD, HEAD),
            (KD, BASIC),
            (KD, specialist),
            (KD, "분리 헤드×2+증류0.5"),
            (KD, "분리 헤드×2+증류0.75"),
        ]:
            yield (a, d, dim), (b, d, dim)
        if d == 3:
            yield (BASIC, d, dim), ("d6_128", d, dim)
            yield (BASIC, d, dim), ("d6_32", d, dim)
        if dim == 32:
            yield (BASIC, d, 32), (BASIC, d, 128)
            yield (BASIC, d, 32), (f"d{d}_128", d, 32)
            yield (specialist, d, 32), (f"d{d}_128", d, 32)
        for a in (BASIC, KD, specialist):
            yield (a, d, dim), (PUBLIC, 6, 128)
    yield (PUBLIC, 6, 32), (PUBLIC, 6, 128)
    yield (BASIC, 3, 32), (BASIC, 6, 32)
    yield (BASIC, 3, 32), (BASIC, 6, 128)
    yield (BASIC, 3, 128), (BASIC, 6, 128)
    yield (KD, 6, 32), (PUBLIC, 6, 32)
    yield (BASIC, 6, 32), (PUBLIC, 6, 32)
    yield ("d6_32", 6, 32), ("d6_128", 6, 128)


def family_weights(families):
    # 73개 라벨 블록을 복원추출한다. 쿼리 가중 평균의 분모도 매번 다시 계산한다.
    unique, positions = np.unique(families, return_inverse=True)
    n = len(unique)
    rng = np.random.default_rng(20261213)
    draws = rng.multinomial(n, np.full(n, 1 / n), size=20000)
    weights = draws[:, positions]
    return weights / weights.sum(axis=1, keepdims=True)


def summarize(results, families, subsets):
    all_weights = family_weights(families)
    rows = []
    for a, b in comparisons():
        seeds = SEEDS if a[0] != PUBLIC else [0]
        left = np.stack([results[a][s] for s in seeds])
        right = np.stack([results[b][s if b[0] != PUBLIC else 0] for s in seeds])
        delta = left - right
        # 두 종류의 변동을 분리한다. family 구간은 관측한 학습 시드들을 고정한다.
        ci = np.percentile(all_weights @ delta.mean(axis=0).T, [2.5, 97.5], axis=0)
        for name, mask in subsets.items():
            av, bv = left[:, :, mask].mean((0, 2)), right[:, :, mask].mean((0, 2))
            diffs = delta[:, :, mask].mean(axis=2)
            for j, k in enumerate(KS):
                if name != "전체" and k not in [10, 100]:
                    continue
                s = diffs[:, j]
                margin = (
                    2.7764451052 * s.std(ddof=1) / np.sqrt(5) if len(s) == 5 else None
                )
                lo, hi = (
                    (s.mean() - margin, s.mean() + margin)
                    if margin is not None
                    else ("", "")
                )
                low, high = ci[:, j] if name == "전체" else ("", "")
                row = [
                    *a,
                    *b,
                    name,
                    int(mask.sum()),
                    k,
                    av[j],
                    bv[j],
                    av[j] - bv[j],
                    lo,
                    hi,
                    low,
                    high,
                    (left[:, j, mask] > 0).mean() * 100,
                    (right[:, j, mask] > 0).mean() * 100,
                ]
                rows.append(
                    [
                        round(float(v), 6) if isinstance(v, (float, np.floating)) else v
                        for v in row
                    ]
                )
    return rows


def main():
    target = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else ROOT.parent / "generated" / "비교별_재집계.csv"
    )
    with (
        ZipFile(ROOT / "source_v0.1.0.zip") as repo,
        ZipFile(ROOT / "original_logs.zip") as evidence,
    ):
        rows = summarize(*load_results(repo, evidence))
    target.parent.mkdir(exist_ok=True, parents=True)
    with target.open("x", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "모델A",
                "층A",
                "차원A",
                "모델B",
                "층B",
                "차원B",
                "질의 부분집합",
                "질의 수",
                "K",
                "A 회수율(%)",
                "B 회수율(%)",
                "A-B(%p)",
                "시드95% 하한",
                "시드95% 상한",
                "family95% 하한",
                "family95% 상한",
                "A 적중률(%)",
                "B 적중률(%)",
            ]
        )
        writer.writerows(rows)
    print(target, len(rows), "행")


if __name__ == "__main__":
    main()
