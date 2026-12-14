"""기본 실험의 2차원 접촉 지도와 검색 비교 그림."""

import os
import csv
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np

ROOT = Path(__file__).resolve().parent
font = os.environ.get("KOREAN_FONT", "/System/Library/Fonts/AppleSDGothicNeo.ttc")
dark = "#112E43"
teal = "#00796E"
orange = "#B6431B"
gray = "#4D667C"
grid = "#D9E4E8"
im = Image.new("RGB", (1920, 1080), "white")
draw = ImageDraw.Draw(im)


def text(x, y, label, size=30, color=dark, bold=False, anchor="lm"):
    draw.text(
        (x, y),
        label,
        font=ImageFont.truetype(font, size),
        fill=color,
        anchor=anchor,
        stroke_width=int(bold),
        stroke_fill=color,
    )


def rows(name):
    with (ROOT / "results" / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


text(80, 66, "Progres   /   3층·6층 공동 학습 모델   ·   32차원 검색", 28, teal, True)
text(
    80,
    145,
    "3층 검색은 무작위 연결보다 장거리 접촉을 지울 때 더 약해졌다",
    52,
    dark,
    True,
)
text(
    80,
    215,
    "질의 그래프의 연결만 제거했다. 비교군마다 도메인별로 똑같은 수의 연결을 지우고 DB는 유지했다.",
    32,
    gray,
)
draw.line((80, 257, 1840, 257), fill=grid, width=3)
p = ROOT.parents[1] / "training/data"
mf = json.loads((p / "scale_manifest.json").read_bytes())
s = mf["validation_query_ids"][0]
x = np.loadtxt(p / "coords" / s)
n = len(x)
text(80, 319, f"첫 검증 질의의 접촉 지도    ·    {s}", 33, dark, True)
ox, oy = 134, 384
scale = 510 / n
draw.rectangle((ox, oy, ox + 510, oy + 510), fill="#F2F6F8")
for i, j in zip(*np.where(np.linalg.norm(x[:, None] - x[None, :], axis=-1) <= 10)):
    if i == j:
        continue
    draw.rectangle(
        (
            ox + scale * j,
            oy + scale * i,
            ox + scale * (j + 1) - 0.5,
            oy + scale * (i + 1) - 0.5,
        ),
        fill=orange if abs(i - j) >= 24 else "#6F899C",
    )
for t in [0, n // 2 - 1, n - 1]:
    text(ox + scale * (t + 0.5), oy - 21, str(t + 1), 21, gray, False, "mm")
    text(ox - 17, oy + scale * (t + 0.5), str(t + 1), 21, gray, False, "rm")
text(ox, 928, "주황색은 순서상 24칸 이상 떨어진 접촉", 26, orange, True)
text(797, 319, "Family Recall@10 (%)", 35, dark, True)
for xx, lab in [(797, "질의 그래프"), (1490, "3층"), (1770, "6층")]:
    text(xx, 400, lab, 30, gray, False, "lm" if xx < 1000 else "rm")
summary = {
    r["condition"]: r
    for r in rows("summary")
    if r["group"] == "all" and r["metric"] == "R10" and r["dim"] == "32"
}
for i, (tag, title, color) in enumerate(
    [
        ("clean", "원래 연결 유지", dark),
        ("random_fixed", "무작위 제거", gray),
        ("far_fixed", "장거리 접촉 제거", orange),
    ]
):
    y = 490 + 94 * i
    draw.line((790, y - 48, 1800, y - 48), fill=grid, width=2)
    text(797, y, title, 34, color, True)
    for d, xx in [(3, 1490), (6, 1770)]:
        text(
            xx, y, f"{float(summary[tag]['layer' + str(d)]):.2f}", 40, color, True, "rm"
        )
draw.rounded_rectangle((790, 755, 1812, 927), radius=18, fill="#EFF7F5")
text(
    821,
    805,
    "무작위 제거 대비 추가 하락    3층 3.12%p    /    6층 2.19%p",
    31,
    teal,
    True,
)
text(821, 871, "두 층 차이 0.93%p의 95% 구간은 0을 포함한다.", 30, dark)
draw.line((80, 964, 1840, 964), fill=grid, width=2)
text(
    80,
    1014,
    "검증 질의 100개   ·   DB 4,000개   ·   학습 시드 5개   ·   제거 위치 5회 표집   ·   평균 9.79% 제거   |   원자 좌표와 초기 노드 특성 고정",
    26,
    gray,
)
im.save(ROOT / "접촉실험.png")
