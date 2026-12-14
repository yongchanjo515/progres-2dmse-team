"""검산된 CSV로 발표용 그래프 두 장을 만든다."""

from pathlib import Path
import csv
import os
from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parents[1] / "report"
FONT = os.getenv("KOREAN_FONT") or next(
    (
        str(p)
        for p in map(
            Path,
            [
                "/System/Library/Fonts/AppleSDGothicNeo.ttc",
                "C:/Windows/Fonts/malgun.ttf",
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            ],
        )
        if p.is_file()
    ),
    "",
)
OUT = BASE.parent / "generated"

navy = "#142C42"
teal = "#067D75"
rust = "#B24D25"
gray = "#54687C"
line = "#D6DFE6"


def rows(name):
    with (BASE / (name + ".csv")).open(encoding="utf-8-sig") as h:
        return list(csv.DictReader(h))


def label(x, y, s, n=32, color=navy, anchor="lm", heavy=False):
    draw.text(
        (x, y),
        str(s),
        font=ImageFont.truetype(FONT, n, index=0),
        anchor=anchor,
        fill=color,
        stroke_width=1 if heavy else 0,
        stroke_fill=color,
    )


def sheet(head, title, note):
    global draw
    im = Image.new("RGB", (1920, 1080), "white")
    draw = ImageDraw.Draw(im)
    label(85, 76, head, 29, teal, heavy=True)
    label(85, 157, title, 60, heavy=True)
    label(85, 231, note, 33, gray)
    draw.line((85, 942, 1835, 942), fill=line, width=2)
    label(
        85,
        1004,
        "Progres    /    ASTRAL 2.08 부분집합    ·    검증 질의 100개    ·    검색 DB 4,000개    ·    학습 시드 42~46",
        27,
        gray,
    )
    return im


def effects():
    chart = sheet(
        "01    /    3층 · 32차원 검색",
        "3층 출력에 직접 손실을 줄 때 개선 폭이 가장 컸다",
        "Recall@10 변화량(%p)    ·    점은 5개 시드 평균, 선은 같은 시드끼리 비교한 95% t 신뢰구간",
    )
    source = rows("짝비교")

    def x(v):
        return 685 + (v + 2) * 60

    for v in [-2, 0, 2, 4, 6, 8, 10, 12]:
        draw.line(
            (x(v), 333, x(v), 856),
            fill=gray if not v else line,
            width=3 if not v else 2,
        )
        label(x(v), 890, str(v), 27, gray, "mm")
    label(1695, 305, "평균 변화량", 28, gray, "mm")
    for i, (name, t, sub) in enumerate(
        [
            ("D-F", "깊이 학습 추가", "6층 128 → 3·6층 128"),
            ("DW-W", "깊이 학습 추가", "6층 32·128 → 3·6층 32·128"),
            ("W-F", "차원 학습 추가", "6층 128 → 6층 32·128"),
            ("DW-D", "차원 학습 추가", "3·6층 128 → 3·6층 32·128"),
        ]
    ):
        y = 396 + i * 132
        color = teal if i < 2 else rust
        (r,) = [
            r
            for r in source
            if r["비교"] == name
            and r["층"] == "3"
            and r["차원"] == "32"
            and r["K"] == "10"
        ]
        a, b, c = [
            float(r[key]) for key in ["시드95 하한", "평균차(%p)", "시드95 상한"]
        ]
        label(87, y - 20, t, 37, color, heavy=True)
        label(87, y + 26, sub, 29, gray)
        draw.line((x(a), y, x(c), y), fill=color, width=6)
        for lim in (a, c):
            draw.line((x(lim), y - 14, x(lim), y + 14), fill=color, width=4)
        draw.ellipse((x(b) - 14, y - 14, x(b) + 14, y + 14), fill=color)
        label(1695, y - 10, f"{b:+.2f}", 45, color, "mm", True)
        label(1695, y + 31, f"[{a:+.2f}, {c:+.2f}]", 26, gray, "mm")
    chart.save(OUT / "01_학습효과.png")


def projection():
    chart = sheet(
        "02    /    6층 · 128차원 전용 모델",
        "같은 32차원이라도 벡터를 줄이는 방법이 중요했다",
        "동일한 6층 벡터를 사용했다. SVD는 검색 DB에서만 구한 32개 방향으로 벡터를 투영했다.",
    )
    source = rows("투영대조")
    shared = rows("후보겹침")
    for side, (x, head) in enumerate(
        [(425, "Family Recall@10 (%)"), (1205, "원래 상위 10개 후보 유지율 (%)")]
    ):
        label(x, 330, head, 34, navy, heavy=True)
        for v in [0, 25, 50, 75, 100]:
            xx = x + v * 5.15
            draw.line((xx, 395, xx, 820), fill=line, width=2)
            label(xx, 860, v, 25, gray, "mm")
        for j, (mode, title, col) in enumerate(
            [
                ("full", "전체 128차원", gray),
                ("prefix", "앞 32차원", rust),
                ("SVD", "SVD 32차원", teal),
            ]
        ):
            y = 465 + j * 143
            (r,) = [
                v
                for v in source
                if v["모델"] == "F" and v["층"] == "6" and v["투영"] == mode
            ]
            rate = float(r["R10"])
            if side:
                values = [
                    float(v["원래 후보 유지율(%)"])
                    for v in shared
                    if v["모델"] == "F"
                    and v["층"] == "6"
                    and v["방법"] == mode
                    and v["K"] == "10"
                ]
                rate = 100 if mode == "full" else sum(values) / len(values)
            else:
                label(86, y, title, 36, col, heavy=True)
            end = x + rate * 5.15
            draw.rectangle((x, y - 28, end, y + 28), fill=col)
            label(end + 15, y, f"{rate:.2f}", 33, col, heavy=True)
    chart.save(OUT / "02_압축방식.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if not FONT:
        raise SystemExit("한글 글꼴 파일 경로를 KOREAN_FONT로 설정하세요.")
    effects()
    projection()
