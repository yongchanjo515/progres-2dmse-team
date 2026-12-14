"""질의별 적중 수로부터 600개 회수율과 주 비교를 표준 라이브러리로 검산한다."""

from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / "report" / name).open(encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))


def main():
    if not __debug__:
        raise SystemExit("검산은 python -O 옵션을 빼고 실행하세요.")
    sums = ROOT / "SHA256SUMS.txt"
    if sums.exists():
        for line in sums.read_text(encoding="utf-8").splitlines():
            sha, rel = line.split("  ", 1)
            assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == sha, rel
        print("제출 파일 SHA-256 일치")
    mf = json.loads((ROOT / "training/data/scale_manifest.json").read_bytes())
    f = mf["families"]
    qs = mf["validation_query_ids"]
    num = Counter(f[g] for g in mf["gallery_ids"])
    assert len(set(qs)) == 100 and not set(qs) & set(mf["gallery_ids"])
    groups = defaultdict(list)
    for row in read("query_hits.csv"):
        key = (row["method"], row["seed"], row["depth"], row["dim"])
        group = groups[key]
        assert qs[len(group)] == row["query"]
        n = int(row["positives"])
        a, b = int(row["hits10"]), int(row["hits100"])
        assert (
            n == num[f[row["query"]]] and 0 <= a <= min(10, n) and a <= b <= min(n, 100)
        )
        group.append((100 * a / n, 100 * b / n))
    scores = {}
    for key, items in groups.items():
        assert len(items) == 100
        for k, values in zip([10, 100], zip(*items)):
            scores[(*key, k)] = statistics.mean(values)
    expected = read("시드별.csv")
    assert len(scores) == 600 and len(expected) == 300
    for row in expected:
        for k in (10, 100):
            score = scores[row["조건"], row["시드"], row["층"], row["차원"], k]
            assert abs(score - float(row[f"R{k}"])) < 1e-6
    print("30,000개 질의 기록과 600개 평균 점수 일치")
    pairs = read("짝비교.csv")
    assert len(pairs) == 192
    for row in pairs:

        def value(m):
            return scores[m, seed, row["층"], row["차원"], int(row["K"])]

        diff = []
        for seed in map(str, range(42, 47)):
            if row["비교"] == "상호작용":
                diff.append(value("DW") - value("D") - value("W") + value("F"))
            else:
                a, b = row["비교"].split("-")
                diff.append(value(a) - value(b))
        delta = statistics.mean(diff)
        margin = 2.7764451052 * statistics.stdev(diff) / 5**0.5
        for col, calc in zip(
            ("평균차(%p)", "시드95 하한", "시드95 상한"),
            [delta, delta - margin, delta + margin],
        ):
            assert abs(float(row[col]) - calc) < 1e-6
        if row["층"] == "3" and row["차원"] == "32" and row["K"] == "10":
            print(
                f"{row['비교']:6} {delta:+.2f}%p  [{delta - margin:+.2f}, {delta + margin:+.2f}]"
            )
    print("짝 비교 192개와 시드 95% 구간 일치")


if __name__ == "__main__":
    main()
