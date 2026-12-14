"""발표용 검증 사례 한 장을 만든다. KOREAN_FONT에 한글 글꼴 경로를 지정할 수 있다."""

import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from compression_demo import compare

root = Path(__file__).resolve().parent
font = os.getenv("KOREAN_FONT", "/System/Library/Fonts/AppleSDGothicNeo.ttc")
navy = "#12293d"
teal = "#00786e"
orange = "#ae4b20"
slate = "#49627a"
line = "#d8e1e8"
im = Image.new("RGB", (1920, 1080), "white")
draw = ImageDraw.Draw(im)


def label(x, y, s, size, color=navy, heavy=False, anchor="lm"):
    draw.text(
        (x, y),
        str(s),
        font=ImageFont.truetype(font, size),
        anchor=anchor,
        fill=color,
        stroke_width=int(heavy),
        stroke_fill=color,
    )


db, small, q, basis = [
    np.load(root / f"{n}.npy") for n in ("db128", "db32", "query128", "basis")
]
ids, labs = np.array(
    [row.split() for row in (root / "labels.txt").read_text().splitlines()]
).T
table, ranks = compare(db, small, q, basis, labs)
changed = [i for i in range(100) if set(ranks[0][i, :10]) != set(ranks[2][i, :10])]
assert changed == [23]
idx = changed[0]
label(
    75,
    65,
    "공개 Progres    /    6층 출력    /    추가 학습 없는 압축 실험",
    29,
    teal,
    True,
)
label(75, 142, "100개 질의 중 99개에서 상위 10개 후보가 그대로 남았다", 59, navy, True)
label(
    75,
    211,
    "공개 모델의 마지막 출력층 가중치에서 32개 방향을 구해 질의와 DB에 동일한 투영을 적용했다.",
    33,
    slate,
)
draw.line((75, 260, 1840, 260), fill=line, width=3)
label(80, 321, "저장량과 검색 품질", 37, navy, True)
label(988, 321, "후보가 달라진 유일한 질의", 37, navy, True)
label(1830, 321, ids[4000 + idx], 31, teal, True, "rm")
for x, t in [(83, "저장 방식"), (470, "R@10"), (701, "R@100"), (900, "후보 유지율")]:
    label(x, 404, t, 28, slate, False, "lm" if x == 83 else "rm")
for i, (name, r10, r100, rate, count) in enumerate(table):
    y = 480 + 86 * i
    color = [navy, orange, teal][i]
    label(83, y, ["원본 128차원", "앞 32차원", "가중치 SVD 32차원"][i], 31, color, True)
    for x, val in [(470, r10), (701, r100), (900, rate)]:
        label(x, y, f"{val:.2f}%", 33, color, True, "rm")
draw.rounded_rectangle((78, 735, 900, 932), radius=16, fill="#ecf7f5")
label(115, 789, "DB 벡터와 투영 행렬의 FP32 저장량", 29, slate)
label(115, 868, "2,048,000 → 528,384 B  (74.2% 감소)", 43, teal, True)
for x, txt in [(1040, "순위"), (1340, "원본 128차원"), (1654, "가중치 SVD 32차원")]:
    label(x, 404, txt, 28, slate, False, "mm")
for j in range(10):
    y = 463 + j * 50
    a, b = ranks[0][idx, j], ranks[2][idx, j]
    if a != b:
        draw.rounded_rectangle((988, y - 24, 1830, y + 24), radius=8, fill="#fff0e6")
    label(1040, y, j + 1, 25, slate, False, "mm")
    for x, v in [(1340, a), (1654, b)]:
        hit = labs[v] == labs[4000 + idx]
        label(
            x,
            y,
            ids[v] + ("   ✓" if hit else ""),
            29,
            teal if hit else orange if a != b else navy,
            hit,
            "mm",
        )
label(1000, 965, "✓  같은 family     ·     바뀐 10위 후보는 둘 다 오답", 26, slate)
draw.line((75, 995, 1840, 995), fill=line, width=2)
label(
    77,
    1035,
    "검증 질의 100개  ·  DB 4,000개  |  후보 유지율은 순서를 무시한 Top-10 교집합 비율이며, 정답 회수율과 구분한다.",
    27,
    slate,
)
im.save(root / "압축결과.png")
