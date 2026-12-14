"""발표 자료. 선택 기능으로 Pillow와 한글 글꼴이 필요하다."""

from pathlib import Path
import csv
import os
from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).resolve().parent
font = os.getenv("KOREAN_FONT", "/System/Library/Fonts/AppleSDGothicNeo.ttc")
im = Image.new("RGB", (1920, 1080), "white")
dr = ImageDraw.Draw(im)
ink = "#112D42"
teal = "#037B73"
gray = "#53687C"
rust = "#B44720"


def txt(x, y, text, size, color=ink, bold=False, anchor="lm"):
    dr.text(
        (x, y),
        str(text),
        fill=color,
        anchor=anchor,
        font=ImageFont.truetype(font, size),
        stroke_width=int(bold),
        stroke_fill=color,
    )


def read(path):
    with (root / path).open(encoding="utf-8-sig") as h:
        return list(csv.DictReader(h))


rows = read("comparisons.csv")


def val(metric, mode):
    for r in rows:
        if (
            r["group"] == "all"
            and r["dim"] == "32"
            and r["metric"] == metric
            and r["comparison"] == ("DW3-DW6" if mode == 2 else "DW3-W3")
        ):
            return float(r["A" if mode == 1 else "B"])
    raise ValueError(metric)


txt(
    76,
    65,
    "Progres    /    SCOPe 단백질 구조 검색     ·     32차원 출력",
    29,
    teal,
    True,
)
txt(76, 142, "중간층을 학습하자 상위 10개에서 다른 fold의 후보가 줄었다", 55, ink, True)
txt(
    76,
    215,
    "모든 방법에서 같은 질의 100개와 DB 4,000개를 사용했다. 각 수치는 학습 시드 5개와 질의에 대한 평균이다.",
    31,
    gray,
)
dr.line((76, 258, 1840, 258), fill="#D9E1E6", width=3)
txt(76, 330, "상위 10개 후보의 구성", 38, ink, True)
colors = [teal, "#54789E", rust]
for x, title, co in zip(
    [76, 362, 775], ["같은 family", "같은 fold · 다른 family", "다른 fold"], colors
):
    dr.rectangle((x, 396, x + 23, 419), fill=co)
    txt(x + 35, 408, title, 28, gray)
for i, (title, sub) in enumerate(
    [
        ("W · 3층", "6층만 학습"),
        ("DW · 3층", "3층과 6층 학습"),
        ("DW · 6층", "같은 모델 최종층"),
    ]
):
    y = 545 + 143 * i
    txt(76, y - 17, title, 34, ink, True)
    txt(76, y + 26, sub, 25, gray)
    a = val("family_count", i)
    b = val("other_count", i)
    x = 320
    for j, amt in enumerate([a, 10 - a - b, b]):
        end = x + amt * 82
        dr.rectangle((x, y - 43, end - 2, y + 43), fill=colors[j])
        txt((x + end) / 2, y, f"{amt:.2f}", 35, "white", True, "mm")
        x = end
dr.rounded_rectangle((1197, 318, 1840, 899), radius=20, fill="#EFF7F6")
txt(1236, 390, "후보 두 개의 길이가 같다면?", 34, teal, True)
txt(1236, 470, "정답과 잔기 수가 같은 다른 fold 후보를", 28, ink)
txt(1236, 515, "짝지어 정답의 점수가 높은 비율을 계산했다.", 28, ink)
(r,) = [
    v
    for v in read("length_checks.csv")
    if v["dim"] == "32"
    and v["metric"] == "equal_length_win"
    and v["subset"] == "all"
    and v["comparison"] == "DW3-W3"
]
for i, (label, k) in enumerate([("W · 3층", "B"), ("DW · 3층", "A")]):
    txt(1236, 632 + 98 * i, label, 33, ink, True)
    txt(1795, 632 + 98 * i, f"{float(r[k]):.2f}%", 53, teal if i else gray, True, "rm")
txt(1236, 834, "다섯 시드에서 모두 개선  (+6.87%p)", 30, teal, True)
dr.line((76, 950, 1840, 950), fill="#D9E1E6", width=3)
txt(
    76,
    1003,
    "검증셋 사후 분석    |    왼쪽은 질의당 평균 후보 수, 오른쪽은 두 후보의 순위 비교다. 오른쪽 지표는 Recall@10과 다르다.",
    28,
    gray,
)
im.save(root / "구조검색.png")
