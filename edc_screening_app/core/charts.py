# -*- coding: utf-8 -*-
"""SVG 차트 — 벤치마크 서비스에서 가져온 시각화

외부 차트 라이브러리를 쓰지 않고 SVG를 직접 만든다. 이유가 셋이다.
  1. 화면(Streamlit)과 보고서(HTML→PDF)에 같은 코드를 쓸 수 있다
  2. 벡터라 PDF에서 선명하다
  3. 색·폰트를 프로젝트 팔레트에 정확히 맞출 수 있다

출처
----
radar          ProTox 3.0 Toxicity Radar Chart
distribution   ProTox 3.0 "Comparison of input compound with dataset compounds"
               (검은선 = 입력 물질, 빨간선 = 데이터셋 평균)
scale_bar      ProTox 3.0 Toxicity Class 1~6 색상 스케일
mini_heatmap   물질 목록 테이블용 · NR 5종을 한 행에 압축
donut          등급 분포
"""
from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence

import numpy as np

INK = "#1E1B33"
MUTED = "#8582A3"
BORDER = "#E7E4F3"
BLUE = "#5B3FF0"        # 주 색상 · 바이올렛
RED = "#DC2626"
AMBER = "#D97706"
GREEN = "#059669"
PURPLE = "#6D5BA6"      # 판정보류 · 차분한 보라
LAV = "#D5CDFA"

GRADE_FILL = {"High": RED, "Medium": AMBER, "Low": GREEN, "판정 보류": PURPLE}


def _esc(s: str) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


# ---------------------------------------------------------------- Radar
def radar(
    labels: Sequence[str],
    values: Sequence[float],
    size: int = 260,
    threshold: float | Sequence[float] = 0.5,
    muted: bool = False,
) -> str:
    """NR 5종 예측 확률 방사형. ProTox Radar Chart 패턴.

    `threshold` 는 **축마다 다를 수 있다.** 수용체별 모델이 저마다 학습
    양성 비율 지점에서 임계값을 잡아 0.168~0.422 로 흩어져 있기 때문이다.
    하나의 원으로 그리면 NR-ER-LBD(임계값 0.2394)처럼 선 아래에 찍히고도
    활성인 축이 생겨 그림과 표가 어긋난다. 그래서 수를 하나 받으면 원을,
    수열을 받으면 축마다 제 임계값을 이은 점선 다각형을 그린다.

    muted=True면 회색으로 그린다 (판정보류 물질의 참고값 표시용).
    """
    n = len(labels)
    if n < 3:
        return ""
    cx = cy = size / 2
    r = size / 2 - 42
    stroke = MUTED if muted else BLUE
    fill = "rgba(109,91,166,.18)" if muted else "rgba(91,63,240,.16)"

    def pt(i: int, frac: float) -> tuple[float, float]:
        ang = -math.pi / 2 + 2 * math.pi * i / n
        return cx + r * frac * math.cos(ang), cy + r * frac * math.sin(ang)

    out = [f'<svg viewBox="0 0 {size} {size}" width="{size}" height="{size}" '
           f'xmlns="http://www.w3.org/2000/svg" font-family="Malgun Gothic,sans-serif">']

    # 격자 원
    for frac in (0.25, 0.5, 0.75, 1.0):
        out.append(f'<circle cx="{cx}" cy="{cy}" r="{r * frac:.1f}" fill="none" '
                   f'stroke="{BORDER}" stroke-width="1"/>')
    # 축
    for i in range(n):
        x, y = pt(i, 1.0)
        out.append(f'<line x1="{cx}" y1="{cy}" x2="{x:.1f}" y2="{y:.1f}" '
                   f'stroke="{BORDER}" stroke-width="1"/>')
    # 임계값 · 축마다 다르면 다각형, 하나면 원
    if isinstance(threshold, (int, float)):
        thr = [float(threshold)] * n
        same = True
    else:
        thr = [float(t) for t in threshold][:n]
        thr += [thr[-1] if thr else 0.5] * (n - len(thr))
        same = len(set(round(t, 6) for t in thr)) == 1
    if same:
        out.append(f'<circle cx="{cx}" cy="{cy}" r="{r * thr[0]:.1f}" fill="none" '
                   f'stroke="{RED}" stroke-width="1" stroke-dasharray="3 3" '
                   f'opacity=".55"/>')
    else:
        tp = " ".join(f"{x:.1f},{y:.1f}" for x, y in
                      (pt(i, max(0.0, min(1.0, t))) for i, t in enumerate(thr)))
        out.append(f'<polygon points="{tp}" fill="none" stroke="{RED}" '
                   f'stroke-width="1" stroke-dasharray="3 3" opacity=".55"/>')
    # 값 다각형
    poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in
                    (pt(i, max(0.0, min(1.0, float(v)))) for i, v in enumerate(values)))
    out.append(f'<polygon points="{poly}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
    for i, v in enumerate(values):
        x, y = pt(i, max(0.0, min(1.0, float(v))))
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{stroke}"/>')
    # 라벨
    for i, lab in enumerate(labels):
        x, y = pt(i, 1.19)
        anchor = "middle"
        if x > cx + 6:
            anchor = "start"
        elif x < cx - 6:
            anchor = "end"
        out.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="11" fill="{MUTED}" '
                   f'text-anchor="{anchor}" dominant-baseline="middle">{_esc(lab)}</text>')
        out.append(f'<text x="{x:.1f}" y="{y + 11:.1f}" font-size="11" fill="{INK}" '
                   f'font-weight="700" text-anchor="{anchor}" '
                   f'dominant-baseline="middle">{float(values[i]):.2f}</text>')
    cap = (f"붉은 점선 = 판정 임계값 {thr[0]:.2f}" if same
           else "붉은 점선 = 수용체별 판정 임계값")
    out.append(f'<text x="{cx}" y="{size - 4}" font-size="10" fill="{MUTED}" '
               f'text-anchor="middle">{cap}</text>')
    out.append("</svg>")
    return "".join(out)


# ---------------------------------------------------------------- 분포 비교
def distribution(
    train_values: Iterable[float],
    input_value: float,
    label: str,
    width: int = 420,
    height: int = 130,
    bins: int = 34,
    unit: str = "",
) -> str:
    """학습셋 분포 + 입력 물질 위치 + 평균.

    ProTox 3.0의 "Comparison of input compound with dataset compounds" 패턴.
    검은 세로선 = 입력 물질, 빨간 세로선 = 데이터셋 평균.
    수치만 주면 높낮이를 알 수 없으므로 분포 위에 위치를 찍는다.
    """
    a = np.asarray(list(train_values), dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return ""
    lo, hi = float(a.min()), float(a.max())
    if hi <= lo:
        hi = lo + 1.0
    counts, edges = np.histogram(a, bins=bins, range=(lo, hi))
    cmax = max(int(counts.max()), 1)

    pad_l, pad_r, pad_t, pad_b = 8, 8, 16, 22
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b
    mean = float(a.mean())

    def x_of(v: float) -> float:
        return pad_l + pw * (max(lo, min(hi, v)) - lo) / (hi - lo)

    out = [f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
           f'xmlns="http://www.w3.org/2000/svg" font-family="Malgun Gothic,sans-serif">']
    bw = pw / bins
    for i, c in enumerate(counts):
        h = ph * (c / cmax)
        x = pad_l + i * bw
        out.append(f'<rect x="{x:.2f}" y="{pad_t + ph - h:.2f}" width="{bw * 0.92:.2f}" '
                   f'height="{h:.2f}" fill="{LAV}"/>')
    out.append(f'<line x1="{pad_l}" y1="{pad_t + ph}" x2="{width - pad_r}" '
               f'y2="{pad_t + ph}" stroke="{BORDER}" stroke-width="1"/>')

    xm = x_of(mean)
    out.append(f'<line x1="{xm:.1f}" y1="{pad_t - 3}" x2="{xm:.1f}" y2="{pad_t + ph}" '
               f'stroke="{RED}" stroke-width="1.6" stroke-dasharray="4 3"/>')
    outside = not (lo <= input_value <= hi)
    xi = x_of(input_value)
    col = PURPLE if outside else INK
    out.append(f'<line x1="{xi:.1f}" y1="{pad_t - 6}" x2="{xi:.1f}" y2="{pad_t + ph + 3}" '
               f'stroke="{col}" stroke-width="2.4"/>')
    out.append(f'<circle cx="{xi:.1f}" cy="{pad_t - 8}" r="3.2" fill="{col}"/>')

    out.append(f'<text x="{pad_l}" y="{height - 7}" font-size="10.5" fill="{MUTED}">'
               f'{lo:,.1f}</text>')
    out.append(f'<text x="{width - pad_r}" y="{height - 7}" font-size="10.5" fill="{MUTED}" '
               f'text-anchor="end">{hi:,.1f}</text>')
    tail = " · 학습셋 범위 초과" if outside else ""
    out.append(f'<text x="{width / 2}" y="{height - 7}" font-size="11" fill="{INK}" '
               f'text-anchor="middle">{_esc(label)} <tspan font-weight="700">'
               f'{input_value:,.2f}{_esc(unit)}</tspan>'
               f'<tspan fill="{MUTED}"> (평균 {mean:,.2f}){_esc(tail)}</tspan></text>')
    out.append("</svg>")
    return "".join(out)


# ---------------------------------------------------------------- 스케일 바
def scale_bar(grade: Optional[str], width: int = 300, height: int = 30,
              empty_label: str = "등급 부여 안 함") -> str:
    """등급 위치를 색상 스케일 위에 표시. ProTox Toxicity Class 패턴.

    셋을 **같은 모양**으로 그린다. 예전에는 해당 등급 칸 위에 작은 삼각형
    표식을 올렸는데, 4px 짜리라 막대와 붙어 보여 그 칸만 두껍게 그린 것처럼
    읽혔다. 지금은 모양을 건드리지 않고 **진하기와 글자 굵기**로만 구분한다.
    """
    cells = [("Low", GREEN), ("Medium", AMBER), ("High", RED)]
    out = [f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
           f'xmlns="http://www.w3.org/2000/svg" font-family="Malgun Gothic,sans-serif">']
    gap = 4
    cw = (width - gap * (len(cells) - 1)) / len(cells)
    bar_h = 9
    graded = grade in [c[0] for c in cells]
    for i, (name, col) in enumerate(cells):
        on = (grade == name)
        x = i * (cw + gap)
        out.append(f'<rect x="{x:.1f}" y="1" width="{cw:.1f}" height="{bar_h}" '
                   f'rx="{bar_h / 2:.1f}" fill="{col}" opacity="{1.0 if on else 0.26}"/>')
        # 등급이 없으면 칸 이름을 적지 않는다 — 가운데에 「판정 보류」를
        # 적을 자리라 셋과 겹쳐 읽을 수 없게 된다.
        if graded:
            out.append(f'<text x="{x + cw / 2:.1f}" y="{height - 6}" font-size="11" '
                       f'fill="{col if on else MUTED}" font-weight="{600 if on else 400}" '
                       f'text-anchor="middle">{name}</text>')
    if not graded:
        out.append(f'<text x="{width / 2}" y="{height - 6}" font-size="11" fill="{PURPLE}" '
                   f'font-weight="600" text-anchor="middle">{empty_label}</text>')
    out.append("</svg>")
    return "".join(out)


# ---------------------------------------------------------------- 미니 히트맵
def mini_heatmap(values: Sequence[float], labels: Sequence[str],
                 cell: int = 17, muted: bool = False) -> str:
    """NR 5종을 한 행에 압축. 물질 목록 테이블에서 패턴을 스캔하기 위한 것.

    숫자 5개를 나열하는 것보다 위에서 아래로 훑는 속도가 훨씬 빠르다.
    """
    gap = 2
    w = len(values) * (cell + gap)
    out = [f'<svg viewBox="0 0 {w} {cell + 12}" width="{w}" height="{cell + 12}" '
           f'xmlns="http://www.w3.org/2000/svg" font-family="Malgun Gothic,sans-serif">']
    for i, v in enumerate(values):
        v = max(0.0, min(1.0, float(v)))
        if muted:
            col, op = MUTED, 0.15 + 0.5 * v
        else:
            col = RED if v >= 0.5 else GREEN
            op = 0.18 + 0.82 * (v if v >= 0.5 else (1 - v) * 0.5)
        out.append(f'<rect x="{i * (cell + gap)}" y="0" width="{cell}" height="{cell}" '
                   f'rx="2" fill="{col}" opacity="{op:.2f}"/>')
        out.append(f'<text x="{i * (cell + gap) + cell / 2}" y="{cell + 9}" font-size="8.5" '
                   f'fill="{MUTED}" text-anchor="middle">{_esc(labels[i])}</text>')
    out.append("</svg>")
    return "".join(out)


# ---------------------------------------------------------------- 도넛
def donut(counts: dict[str, int], size: int = 190, hole: float = 0.58) -> str:
    """등급 분포 도넛. 물질 목록 집계용."""
    total = sum(counts.values())
    if total == 0:
        return ""
    cx = cy = size / 2
    r = size / 2 - 6
    out = [f'<svg viewBox="0 0 {size} {size}" width="{size}" height="{size}" '
           f'xmlns="http://www.w3.org/2000/svg" font-family="Malgun Gothic,sans-serif">']
    ang = -math.pi / 2
    for name, n in counts.items():
        if not n:
            continue
        sweep = 2 * math.pi * n / total
        x1, y1 = cx + r * math.cos(ang), cy + r * math.sin(ang)
        x2, y2 = cx + r * math.cos(ang + sweep), cy + r * math.sin(ang + sweep)
        large = 1 if sweep > math.pi else 0
        col = GRADE_FILL.get(name, MUTED)
        out.append(f'<path d="M {cx} {cy} L {x1:.2f} {y1:.2f} '
                   f'A {r} {r} 0 {large} 1 {x2:.2f} {y2:.2f} Z" fill="{col}"/>')
        ang += sweep
    out.append(f'<circle cx="{cx}" cy="{cy}" r="{r * hole:.1f}" fill="#fff"/>')
    out.append(f'<text x="{cx}" y="{cy - 3}" font-size="23" font-weight="700" '
               f'fill="{INK}" text-anchor="middle">{total}</text>')
    out.append(f'<text x="{cx}" y="{cy + 13}" font-size="11" fill="{MUTED}" '
               f'text-anchor="middle">물질</text>')
    out.append("</svg>")
    return "".join(out)


# ---------------------------------------------------------------- 학습셋 분포
_train_cache: dict[str, np.ndarray] = {}


def training_column(column: str) -> Optional[np.ndarray]:
    """학습셋 Descriptor 한 컬럼. 분포 차트용. models/descriptor_matrix.npz에서 읽는다."""
    import pathlib

    if column in _train_cache:
        return _train_cache[column]
    p = pathlib.Path(__file__).resolve().parents[1] / "models" / "descriptor_matrix.npz"
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=True)
    cols = [str(c) for c in z["columns"]]
    if column not in cols:
        return None
    arr = z["X"][:, cols.index(column)].astype(float)
    _train_cache[column] = arr
    return arr


# ---------------------------------------------------------------- 적용범위 공간
def ad_space(
    train_xy: np.ndarray,
    point_xy: Sequence[float],
    evr: Sequence[float],
    outside: bool = False,
    # 가로는 접기 칸을 채울 만큼 넓게. viewBox 가 좁으면 SVG 가 가운데
    # 조그맣게 떠서 구름이 뭉개져 보인다.
    width: int = 720,
    height: int = 300,
    bins: int = 64,
) -> str:
    """학습 화학공간 구름 위에 이 물질의 자리를 찍는다.

    12개 디스크립터를 주성분 둘로 눌러 그린 그림이다. 「모델이 본 적 있는
    자리인가」를 숫자 대신 거리로 보여 준다 — 적용범위 네 관문이 통과·탈락만
    말해 주는 데 비해, 여기서는 **얼마나 변두리인지**가 보인다.

    읽을 때 주의 · 12차원을 2차원으로 눌렀으므로 **구름 안에 찍혔다고
    적용범위 내가 아니다.** 판정은 네 관문으로 하고 이 그림은 위치 참고다.
    누른 두 축이 설명하는 분산 비율을 축에 적어 두어, 얼마나 많이 버리고
    그린 그림인지 읽는 쪽이 알 수 있게 했다.

    구름을 점 5,631개로 찍지 않고 격자로 세어 칠하는 이유는 두 가지다.
    SVG 가 가벼워지고, 점이 겹쳐 뭉개지는 자리의 **밀도**가 드러난다.
    """
    P = np.asarray(train_xy, dtype=float)
    if P.ndim != 2 or P.shape[1] < 2 or P.shape[0] == 0:
        return ""
    px, py = float(point_xy[0]), float(point_xy[1])

    pad_l, pad_r, pad_t, pad_b = 10, 10, 10, 26
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b

    # 축 범위 · 학습셋의 1~99 분위로 자른다. 멀리 떨어진 몇 건이 축을
    # 늘여 구름 전체가 점 하나로 뭉치는 일을 막는다. 입력 물질이 그
    # 밖이면 축을 넓혀 **잘리지 않게** 한다.
    x0, x1 = np.percentile(P[:, 0], [1, 99])
    y0, y1 = np.percentile(P[:, 1], [1, 99])
    mx, my = (x1 - x0) * 0.06 or 1.0, (y1 - y0) * 0.06 or 1.0
    x0, x1 = min(x0 - mx, px - mx), max(x1 + mx, px + mx)
    y0, y1 = min(y0 - my, py - my), max(y1 + my, py + my)

    def sx(v: float) -> float:
        return pad_l + pw * (v - x0) / (x1 - x0)

    def sy(v: float) -> float:
        return pad_t + ph - ph * (v - y0) / (y1 - y0)

    # 격자로 세기 · 빈 칸은 그리지 않는다
    gx = np.clip(((P[:, 0] - x0) / (x1 - x0) * bins).astype(int), 0, bins - 1)
    rows = max(8, int(bins * ph / pw))
    gy = np.clip(((P[:, 1] - y0) / (y1 - y0) * rows).astype(int), 0, rows - 1)
    counts: dict[tuple[int, int], int] = {}
    for i, j in zip(gx.tolist(), gy.tolist()):
        counts[(i, j)] = counts.get((i, j), 0) + 1
    cmax = max(counts.values()) if counts else 1

    cw, ch = pw / bins, ph / rows
    out = [f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
           f'xmlns="http://www.w3.org/2000/svg" font-family="Malgun Gothic,sans-serif">',
           f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" '
           f'fill="none" stroke="{BORDER}" stroke-width="1"/>']
    for (i, j), c in counts.items():
        # 한 건짜리 변두리도 보이게 바닥 투명도를 준다
        o = 0.16 + 0.74 * (math.log1p(c) / math.log1p(cmax))
        x = pad_l + i * cw
        y = pad_t + ph - (j + 1) * ch
        out.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{cw:.2f}" height="{ch:.2f}" '
                   f'fill="{LAV}" fill-opacity="{o:.3f}"/>')

    cx, cy = sx(px), sy(py)
    col = PURPLE if outside else INK
    out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="9" fill="{col}" fill-opacity="0.16"/>')
    out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="{col}" '
               f'stroke="#fff" stroke-width="1.4"/>')

    e1 = f"{evr[0] * 100:.0f}%" if len(evr) > 0 else "—"
    e2 = f"{evr[1] * 100:.0f}%" if len(evr) > 1 else "—"
    tail = " · 이 물질은 바깥" if outside else ""
    out.append(f'<text x="{pad_l}" y="{height - 8}" font-size="10.5" fill="{MUTED}">'
               f'연보라 = 학습 물질 {len(P):,}개 · 진한 점 = 이 물질{_esc(tail)}</text>')
    out.append(f'<text x="{width - pad_r}" y="{height - 8}" font-size="10.5" '
               f'fill="{MUTED}" text-anchor="end">PC1 {e1} · PC2 {e2}</text>')
    out.append("</svg>")
    return "".join(out)


def leverage_dist(
    train_h: Sequence[float],
    value: float,
    threshold: float,
    width: int = 700,
    height: int = 150,
    bins: int = 56,
) -> str:
    """Leverage · 학습셋 분포 위에 이 물질과 기준선을 얹는다.

    왜 분포인가 · Leverage 는 「학습 분포의 중심에서 떨어진 정도」인데,
    0.0221 이라는 숫자만으로는 그게 먼 건지 알 수 없다. 학습 물질
    5,631개가 어디에 몰려 있는지를 깔아 두면 **이 물질이 꼬리 끝에
    있다**는 것이 한눈에 보인다. 디스크립터 분포 그림과 같은 문법이라
    따로 배울 것도 없다.

    축 자르기 · 분포가 심하게 오른쪽으로 치우쳐(중앙값 0.0014, 최대
    0.155) 그대로 그리면 전부 첫 칸에 뭉친다. 99 분위에서 자르되
    기준선과 이 물질이 **반드시 들어오도록** 넓히고, 잘려 나간 학습
    물질 수를 적어 둔다.
    """
    a = np.asarray(list(train_h), dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return ""
    hi = max(float(np.percentile(a, 99)), threshold * 1.6, float(value) * 1.1)
    lo = 0.0
    counts, _edges = np.histogram(a, bins=bins, range=(lo, hi))
    cmax = max(int(counts.max()), 1)
    over = int((a > hi).sum())

    pad_l, pad_r, pad_t, pad_b = 10, 10, 18, 30
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b

    def x_of(v: float) -> float:
        return pad_l + pw * (max(lo, min(hi, v)) - lo) / (hi - lo)

    out = [f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
           f'xmlns="http://www.w3.org/2000/svg" font-family="Malgun Gothic,sans-serif">']
    bw = pw / bins
    for i, c in enumerate(counts):
        if not c:
            continue
        # 꼬리 칸이 1~2건이면 선으로도 안 보인다. 제곱근으로 눌러 둔다.
        h = ph * math.sqrt(c / cmax)
        out.append(f'<rect x="{pad_l + i * bw:.2f}" y="{pad_t + ph - h:.2f}" '
                   f'width="{bw * 0.92:.2f}" height="{h:.2f}" fill="{LAV}"/>')
    out.append(f'<line x1="{pad_l}" y1="{pad_t + ph}" x2="{width - pad_r}" '
               f'y2="{pad_t + ph}" stroke="{BORDER}" stroke-width="1"/>')

    xt = x_of(threshold)
    out.append(f'<line x1="{xt:.1f}" y1="{pad_t - 4}" x2="{xt:.1f}" y2="{pad_t + ph}" '
               f'stroke="{RED}" stroke-width="1.6" stroke-dasharray="4 3"/>')
    out.append(f'<text x="{xt + 4:.1f}" y="{pad_t - 6}" font-size="10.5" fill="{RED}">'
               f'기준 {threshold:.5f}</text>')

    over_thr = float(value) > threshold
    col = RED if over_thr else INK
    xv = x_of(value)
    out.append(f'<line x1="{xv:.1f}" y1="{pad_t - 4}" x2="{xv:.1f}" y2="{pad_t + ph + 4}" '
               f'stroke="{col}" stroke-width="2.4"/>')
    out.append(f'<circle cx="{xv:.1f}" cy="{pad_t - 7}" r="3.4" fill="{col}"/>')

    out.append(f'<text x="{pad_l}" y="{height - 9}" font-size="10.5" fill="{MUTED}">0</text>')
    tail = f" · 이 밖에 {over:,}건" if over else ""
    out.append(f'<text x="{width - pad_r}" y="{height - 9}" font-size="10.5" fill="{MUTED}" '
               f'text-anchor="end">{hi:.4f}{_esc(tail)}</text>')
    out.append(f'<text x="{width / 2}" y="{height - 9}" font-size="11" fill="{INK}" '
               f'text-anchor="middle">학습 물질 {len(a):,}개의 Leverage '
               f'<tspan fill="{MUTED}">· 이 물질 </tspan>'
               f'<tspan font-weight="700" fill="{col}">{value:.5f}</tspan></text>')
    out.append("</svg>")
    return "".join(out)


# ---------------------------------------------------------------- 적용범위 4칸
#
#  네 관문을 **한 화면에서 동시에** 본다. 다른 구역에 흩어 두면 발표
#  중에 스크롤해야 하고, 그 순간 「네 가지를 다 봤다」가 전달되지 않는다.
#
#  네 그림이 공유하는 문법 · 한 번 익히면 네 칸이 같이 읽힌다
#      빨간 점선 = 기준       진한 표시 = 이 물질
#      분홍 바탕 = 위험 구역   연보라 = 학습셋
#  방향(큰 쪽이 안전인지 작은 쪽이 안전인지)은 관문마다 다른데, 그걸
#  외우게 하지 않고 **분홍이 칠해진 쪽이 위험**으로 읽게 한다.

_PINK = "#FDECEE"


def _panel_open(width: int, height: int) -> list[str]:
    return [f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
            f'xmlns="http://www.w3.org/2000/svg" font-family="Malgun Gothic,sans-serif">']


def ad_panel_descriptors(
    values: Sequence[float], lows: Sequence[float], highs: Sequence[float],
    width: int = 320, height: int = 96,
) -> str:
    """분자기술자 영역 · 12개 값이 학습셋 범위 안에 있는가.

    세로 축 12개를 나란히 세우고 각 축의 학습셋 min~max 를 띠로 칠한
    뒤 이 물질의 값을 점으로 찍는다. **점이 전부 띠 안에 있으면 통과**
    라, 세어 보지 않아도 한눈에 들어온다. 벗어난 점은 띠 밖에 빨갛게
    남으므로 몇 개가 어디로 벗어났는지도 같이 보인다.
    """
    n = len(values)
    if not n:
        return ""
    pad_t, pad_b, pad_l, pad_r = 10, 16, 10, 10
    ph = height - pad_t - pad_b
    step = (width - pad_l - pad_r) / n

    out = _panel_open(width, height)
    n_out = 0
    for i, (v, lo, hi) in enumerate(zip(values, lows, highs)):
        x = pad_l + step * (i + 0.5)
        # 축은 범위의 1.35배까지 그려 벗어난 점이 잘리지 않게 한다
        span = (hi - lo) or 1.0
        a0 = min(lo - span * 0.35, v - span * 0.08)
        a1 = max(hi + span * 0.35, v + span * 0.08)

        def y_of(t, a0=a0, a1=a1):
            return pad_t + ph - ph * (t - a0) / (a1 - a0)

        out.append(f'<rect x="{x - 4:.1f}" y="{y_of(hi):.1f}" width="8" '
                   f'height="{max(1.0, y_of(lo) - y_of(hi)):.1f}" rx="2" fill="{LAV}"/>')
        inside = lo <= v <= hi
        if not inside:
            n_out += 1
        out.append(f'<circle cx="{x:.1f}" cy="{y_of(v):.1f}" r="3.1" '
                   f'fill="{INK if inside else RED}" stroke="#fff" stroke-width="1"/>')
    msg = "모든 값이 학습셋 범위 안" if not n_out else f"{n_out}개가 범위 밖"
    out.append(f'<text x="{width / 2}" y="{height - 4}" font-size="10.5" '
               f'text-anchor="middle" fill="{RED if n_out else MUTED}">'
               f'연보라 = 학습셋 범위 · {_esc(msg)}</text>')
    out.append("</svg>")
    return "".join(out)


def ad_panel_fragments(
    freqs: Sequence[float], width: int = 320, height: int = 96,
) -> str:
    """구조 단편 영역 · 이 물질의 조각이 학습셋에 얼마나 흔한가.

    조각 하나를 막대 하나로 세우고 **학습셋 출현율**을 높이로 쓴다.
    「새 조각 0개」라는 말만으로는 간신히 한 건 본 조각인지 절반이
    가진 흔한 조각인지 구별되지 않는다. 높이를 보면 이 물질이 익숙한
    조각으로만 이루어졌는지가 드러난다. 학습셋에 없던 조각은 높이 0
    이라 바닥에 빨갛게 남는다.
    """
    f = [max(0.0, float(x)) for x in freqs]
    if not f:
        return ""
    pad_t, pad_b, pad_l, pad_r = 10, 16, 10, 10
    ph, pw = height - pad_t - pad_b, width - pad_l - pad_r
    bw = pw / len(f)

    out = _panel_open(width, height)
    for i, v in enumerate(f):
        h = ph * v
        novel = v <= 0
        out.append(f'<rect x="{pad_l + i * bw:.2f}" y="{pad_t + ph - max(h, 2.0):.2f}" '
                   f'width="{bw * 0.78:.2f}" height="{max(h, 2.0):.2f}" rx="1" '
                   f'fill="{RED if novel else LAV}"/>')
    out.append(f'<line x1="{pad_l}" y1="{pad_t + ph}" x2="{width - pad_r}" '
               f'y2="{pad_t + ph}" stroke="{BORDER}" stroke-width="1"/>')
    n_novel = sum(1 for v in f if v <= 0)
    msg = "전부 학습셋에 있던 조각" if not n_novel else f"학습셋에 없던 조각 {n_novel}개"
    out.append(f'<text x="{width / 2}" y="{height - 4}" font-size="10.5" '
               f'text-anchor="middle" fill="{RED if n_novel else MUTED}">'
               f'막대 높이 = 학습셋 출현율 · {_esc(msg)}</text>')
    out.append("</svg>")
    return "".join(out)


def ad_panel_similarity(
    sims: Sequence[float], threshold: float, width: int = 320, height: int = 96,
) -> str:
    """Tanimoto 유사도 · 학습셋에 이만큼 닮은 물질이 있었나.

    0~1 수직선에 **가장 닮은 다섯 건을 점으로** 찍는다. 최대값 하나만
    적으면 「딱 하나 비슷한 게 있었다」와 「다섯 건 다 비슷하다」가
    구별되지 않는데, 그 둘은 신뢰도가 다르다. 기준보다 왼쪽은 분홍 —
    유사도는 **클수록 안전**이라 위험 쪽이 왼쪽이다.
    """
    s = sorted((float(x) for x in sims), reverse=True)
    if not s:
        return ""
    pad_l, pad_r, pad_t, pad_b = 12, 12, 26, 18
    pw = width - pad_l - pad_r
    y = pad_t + (height - pad_t - pad_b) * 0.40

    def x_of(v):
        return pad_l + pw * max(0.0, min(1.0, v))

    xt = x_of(threshold)
    out = _panel_open(width, height)
    out.append(f'<rect x="{pad_l}" y="{y - 6}" width="{max(0.0, xt - pad_l):.1f}" '
               f'height="12" rx="3" fill="{_PINK}"/>')
    out.append(f'<line x1="{pad_l}" y1="{y}" x2="{width - pad_r}" y2="{y}" '
               f'stroke="{BORDER}" stroke-width="2"/>')
    out.append(f'<line x1="{xt:.1f}" y1="{y - 13}" x2="{xt:.1f}" y2="{y + 13}" '
               f'stroke="{RED}" stroke-width="1.6" stroke-dasharray="4 3"/>')
    out.append(f'<text x="{xt:.1f}" y="{y - 17}" font-size="10" fill="{RED}" '
               f'text-anchor="middle">기준 {threshold:.2f}</text>')
    for v in s[1:5]:
        out.append(f'<circle cx="{x_of(v):.1f}" cy="{y:.1f}" r="3" '
                   f'fill="{MUTED}" fill-opacity="0.75"/>')
    top = s[0]
    out.append(f'<circle cx="{x_of(top):.1f}" cy="{y:.1f}" r="5" '
               f'fill="{INK if top >= threshold else RED}" stroke="#fff" stroke-width="1.4"/>')
    out.append(f'<text x="{pad_l}" y="{height - 4}" font-size="10.5" fill="{MUTED}">0</text>')
    out.append(f'<text x="{width - pad_r}" y="{height - 4}" font-size="10.5" '
               f'fill="{MUTED}" text-anchor="end">1</text>')
    out.append(f'<text x="{width / 2}" y="{height - 4}" font-size="10.5" '
               f'text-anchor="middle" fill="{MUTED}">가장 닮은 '
               f'<tspan font-weight="700" fill="{INK}">{top:.3f}</tspan>'
               f' · 상위 {len(s[:5])}건</text>')
    out.append("</svg>")
    return "".join(out)


def ad_panel_leverage(
    train_h: Sequence[float], value: float, threshold: float,
    width: int = 320, height: int = 96, bins: int = 40,
) -> str:
    """Leverage · 학습 분포에서 이 물질이 어디쯤인가.

    0.0221 이라는 숫자만으로는 먼 건지 알 수 없다. 학습 물질이 어디에
    몰려 있는지를 깔아 두면 **꼬리 끝에 홀로 선 것**이 보인다. 기준
    오른쪽은 분홍 — Leverage 는 작을수록 안전이라 위험 쪽이 오른쪽이다.
    """
    a = np.asarray(list(train_h), dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return ""
    hi = max(float(np.percentile(a, 99)), threshold * 1.6, float(value) * 1.08)
    counts, _e = np.histogram(a, bins=bins, range=(0.0, hi))
    cmax = max(int(counts.max()), 1)

    pad_l, pad_r, pad_t, pad_b = 10, 10, 20, 16
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b

    def x_of(v):
        return pad_l + pw * max(0.0, min(hi, v)) / hi

    xt = x_of(threshold)
    out = _panel_open(width, height)
    out.append(f'<rect x="{xt:.1f}" y="{pad_t}" width="{width - pad_r - xt:.1f}" '
               f'height="{ph}" fill="{_PINK}"/>')
    bw = pw / bins
    for i, c in enumerate(counts):
        if not c:
            continue
        # 꼬리 칸이 한두 건이면 선으로도 안 보인다. 제곱근으로 눌러 둔다.
        h = ph * math.sqrt(c / cmax)
        out.append(f'<rect x="{pad_l + i * bw:.2f}" y="{pad_t + ph - h:.2f}" '
                   f'width="{bw * 0.9:.2f}" height="{h:.2f}" fill="{LAV}"/>')
    out.append(f'<line x1="{pad_l}" y1="{pad_t + ph}" x2="{width - pad_r}" '
               f'y2="{pad_t + ph}" stroke="{BORDER}" stroke-width="1"/>')
    out.append(f'<line x1="{xt:.1f}" y1="{pad_t - 3}" x2="{xt:.1f}" y2="{pad_t + ph}" '
               f'stroke="{RED}" stroke-width="1.6" stroke-dasharray="4 3"/>')
    out.append(f'<text x="{xt:.1f}" y="{pad_t - 7}" font-size="10" fill="{RED}" '
               f'text-anchor="middle">기준</text>')
    over = float(value) > threshold
    col = RED if over else INK
    xv = x_of(value)
    out.append(f'<line x1="{xv:.1f}" y1="{pad_t - 3}" x2="{xv:.1f}" y2="{pad_t + ph + 3}" '
               f'stroke="{col}" stroke-width="2.4"/>')
    out.append(f'<circle cx="{xv:.1f}" cy="{pad_t - 5}" r="3.2" fill="{col}"/>')
    out.append(f'<text x="{width / 2}" y="{height - 3}" font-size="10.5" '
               f'text-anchor="middle" fill="{MUTED}">연보라 = 학습 {len(a):,}개 · 이 물질 '
               f'<tspan font-weight="700" fill="{col}">{value:.5f}</tspan></text>')
    out.append("</svg>")
    return "".join(out)
