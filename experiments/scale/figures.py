"""발표용 도표를 만든다. KOREAN_FONT로 한글 글꼴 경로를 지정할 수 있다."""

from pathlib import Path
import csv
import os
from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parent
FONT = os.environ.get("KOREAN_FONT", "/System/Library/Fonts/AppleSDGothicNeo.ttc")
dark = "#162C42"
teal = "#007971"
muted = "#52667A"
blue = "#365ABC"
amber = "#B14C1C"
grid = "#D3DFE8"


def rows(name):
    with (BASE / "results" / f"{name}.csv").open(encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def tx(x, y, string, size, color=dark, bold=False, anchor="lm"):
    draw.text(
        (x, y),
        str(string),
        fill=color,
        font=ImageFont.truetype(FONT, size),
        anchor=anchor,
        stroke_width=int(bold),
        stroke_fill=color,
    )


def page(kicker, title, subtitle, footer):
    global draw
    fig = Image.new("RGB", (1920, 1080), "white")
    draw = ImageDraw.Draw(fig)
    tx(80, 66, kicker, 28, teal, True)
    tx(80, 143, title, 55, dark, True)
    tx(80, 210, subtitle, 32, muted)
    draw.line((80, 255, 1840, 255), fill=grid, width=3)
    draw.line((80, 965, 1840, 965), fill=grid, width=2)
    tx(80, 1012, footer, 27, muted)
    return fig


def external():
    data = rows("cath_extra")
    db = {x["method"]: x for x in data}
    fig = page(
        "01   /   Progres 공개 모델     ·     CATH S40 추가 평가",
        "32차원으로 줄여도 원래 상위 10개 후보의 %.2f%%를 유지했다"
        % float(db["weight32"]["overlap10"]),
        "DB 31,884개   ·   질의 15,827개   ·   질의와 같은 PDB에서 나온 후보는 모두 제외",
        "회수율은 정답을 기준으로, 후보 유지율은 128차원 검색의 상위 10개 집합을 기준으로 계산했다. 순서는 무시했다.",
    )
    tx(78, 330, "검색 결과 비교", 37, dark, True)
    for x, s in [
        (80, "저장 방식"),
        (585, "R@10"),
        (820, "R@100"),
        (1110, "후보 유지율"),
    ]:
        tx(x, 429, s, 31, muted, False, "lm" if x == 80 else "rm")
    for i, (m, title, col) in enumerate(
        [
            ("original", "원본 128차원", dark),
            ("prefix32", "앞 32개 좌표", amber),
            ("weight32", "공개 가중치 SVD 32차원", teal),
        ]
    ):
        y = 530 + 120 * i
        draw.line((80, y - 57, 1110, y - 57), fill=grid, width=2)
        tx(80, y, title, 32, col, True)
        for x, k in [(585, "R10"), (820, "R100"), (1110, "overlap10")]:
            tx(x, y, f"{float(db[m][k]):.2f}%", 37, col, True, "rm")
    tx(
        80,
        875,
        "기저는 공개 모델의 출력층에서 한 번만 계산했다. DB와 질의로 다시 맞추지 않았다.",
        27,
        muted,
    )
    draw.rounded_rectangle((1180, 321, 1840, 900), 22, fill="#EFF7F6")
    tx(1220, 385, "32차원 투영과 원본의 R@10 차이", 32, teal, True)
    v = db["weight32"]
    tx(1220, 487, f"{float(v['delta10']):+.3f}%p".replace("−", "-"), 70, dark, True)
    tx(1220, 570, "family 단위 95% 구간", 29, muted)
    tx(
        1220,
        620,
        f"{float(v['lo10']):+.3f} ~ {float(v['hi10']):+.3f}%p",
        37,
        dark,
        True,
    )
    draw.line((1220, 685, 1800, 685), fill="#B8D4D2", width=2)
    tx(1220, 750, "후보 10개가 모두 같은 질의", 30, muted)
    tx(
        1220,
        830,
        f"{int(round(float(v['same_set10']) * int(v['queries']) / 100)):,} / {int(v['queries']):,}",
        49,
        teal,
        True,
    )
    fig.save(BASE / "01_CATH.png")


def curve():
    data = rows("summary")
    fig = page(
        "02   /   공개 출력층의 상위 특이벡터 수",
        "27차원에서 32차원으로 늘릴 때 후보 유지율이 99%를 넘었다",
        "공개 Progres 6층   ·   검색 DB별 질의 400개   ·   분할별 원래 128차원 후보와 비교",
        "두 SCOPe DB는 같은 400개 질의를 쓴다. CATH는 별도 400개다. 오른쪽은 32차원에서 압축 방법만 바꾼 비교다.",
    )
    tx(80, 321, "상위 10개 후보 유지율 (%)", 35, dark, True)
    dims = [8, 16, 24, 27, 32, 48, 64]
    for pct in [20, 40, 60, 80, 100]:
        y = 873 - (pct - 20) * 4.95
        draw.line((154, y, 1030, y), fill=grid, width=2)
        tx(129, y, str(pct), 25, muted, False, "rm")
    for j, d in enumerate(dims):
        tx(175 + 137 * j, 914, str(d), 29, teal if d == 32 else muted, d == 32, "mm")
    tx(1044, 914, "차원", 24, muted)
    tx(1130, 321, "32차원에서의 후보 유지율", 34, dark, True)
    for x, lab in [(1150, "데이터"), (1600, "앞 32개"), (1820, "가중치 투영")]:
        tx(x, 466, lab, 27, muted, False, "lm" if x == 1150 else "rm")
    for i, (key, title, col) in enumerate(
        [
            ("scope40", "SCOPe40", teal),
            ("scope95", "SCOPe95", blue),
            ("cath40", "CATH S40", amber),
        ]
    ):
        vals = {
            r["method"]: float(r["overlap10"]) for r in data if r["database"] == key
        }
        x = 155 + i * 272
        draw.line((x, 397, x + 45, 397), fill=col, width=6)
        tx(x + 60, 397, title, 27, col, True)
        pts = [
            (175 + 137 * j, 873 - (vals["weight" + str(d)] - 20) * 4.95)
            for j, d in enumerate(dims)
        ]
        draw.line(pts, fill=col, width=5)
        for x, y in pts:
            draw.ellipse(
                (x - 7, y - 7, x + 7, y + 7), fill="white", outline=col, width=4
            )
        y = 557 + i * 105
        draw.line((1140, y - 50, 1825, y - 50), fill=grid, width=2)
        tx(1150, y, title, 30, col, True)
        tx(1600, y, f"{vals['prefix32']:.2f}%", 32, muted, False, "rm")
        tx(1820, y, f"{vals['weight32']:.2f}%", 34, dark, True, "rm")
    tx(1150, 885, "48·64차원에서는 세 곡선이 겹친다.", 26, muted)
    fig.save(BASE / "02_차원비교.png")


if __name__ == "__main__":
    external()
    curve()
