# -*- coding: utf-8 -*-
"""화면 공용 요소 — 디자인 시스템 · 헤더/푸터 · 컴포넌트

기본 Streamlit 위젯만 쓰면 규제 컨설팅 서비스로 보이지 않는다.
벤치마크 3곳에서 가져온 시각 언어를 적용한다.

  ProtoPRED    상단 Summary 블록 · 판정 근거 수치 병기
  ProTox 3.0   색상 배지 결과 테이블 · Radar · 분포 비교 · 색상 스케일
  CompTox      좌측 내비 · 색상 게이지 바 · 데이터 가용성 표시

주의 · span에 min-width를 주면 Streamlit이 display를 inline으로 강제해
폭이 무시된다. 레이아웃은 div flex로만 구성한다.
"""
from __future__ import annotations

from typing import Optional, Sequence

import streamlit as st

from .schema import NO_INFO, Assessment

BRAND = "EDC Screening"
BRAND_SUB = "AI 기반 내분비계 장애물질 스크리닝"

C = {
    # 주 색상 · 바이올렛
    "brand": "#5B3FF0", "brand_d": "#4527C4", "tint": "#F0EDFE",
    "lav": "#D5CDFA",            # 연보라 · 태그 · 보조 채움
    # 먹색 계열 (보라 기운을 살짝 섞어 브랜드와 붙는다)
    "ink": "#1E1B33", "dark": "#3F3A5C", "text": "#56527A", "muted": "#8582A3",
    "line": "#E7E4F3", "soft": "#F8F7FD",
    # 판정 색 · 신호등은 그대로 둔다. 규제 도구에서 관습이 강하다.
    "high": "#DC2626", "high_bg": "#FEF2F2",
    "med": "#D97706", "med_bg": "#FFF7ED",
    "low": "#059669", "low_bg": "#ECFDF5",
    # 판정보류 · 차분한 보라. "판단하지 않음"을 뜻하므로 채도를 낮춘다.
    "hold": "#6D5BA6", "hold_bg": "#F2EFFA",
    # 분홍 · 강조용. 드물게만 쓴다 (hero 태그, 무료 요금제 배지).
    "accent": "#F5567B", "accent_bg": "#FFF1F4",
}
GRADE = {
    "High": (C["high"], C["high_bg"]),
    "Medium": (C["med"], C["med_bg"]),
    "Low": (C["low"], C["low_bg"]),
    "판정 보류": (C["hold"], C["hold_bg"]),
}

CSS = f"""
<style>
  #MainMenu, footer, header[data-testid="stHeader"] {{ visibility: hidden; height: 0; }}
  [data-testid="stToolbar"], [data-testid="stDecoration"] {{ display: none !important; }}
  .block-container {{ padding: 0 2.2rem 3rem; max-width: 1180px; }}

  /* ---- 고정 헤더 바 ----
     st.container()는 stLayoutWrapper를 만든다. 그 래퍼를 :has()로 특정해
     sticky를 건다. st.page_link는 흐름 안에 있어야 클라이언트 내비게이션이
     되므로 컨테이너째 고정하는 방식을 쓴다.
     스크롤 컨테이너는 section[data-testid="stMain"]이다. */
  div[data-testid="stLayoutWrapper"]:has(.hdrmark) {{
      position: sticky; top: 0; z-index: 999; background: #fff;
      padding: 12px 0 11px; margin-bottom: 22px;
      border-bottom: 1px solid {C['line']};
      box-shadow: 0 4px 14px -10px rgba(30,27,51,.22); }}
  /* 내비게이션을 헤더로 옮겼으므로 사이드바를 감춘다 */
  section[data-testid="stSidebar"] {{ display: none !important; }}
  [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"],
  [data-testid="stSidebarCollapseButton"] {{ display: none !important; }}

  /* ---- 헤더 내비 ---- */
  [data-testid="stPageLink-NavLink"] {{
      border: none !important; background: transparent !important;
      padding: 6px 2px !important; justify-content: center; }}
  [data-testid="stPageLink-NavLink"] p {{ font-size: 13.5px !important;
      font-weight: 700; color: {C['dark']} !important; margin: 0 !important;
      white-space: nowrap; transition: color .12s; }}
  [data-testid="stPageLink-NavLink"]:hover p {{ color: {C['brand']} !important; }}
  [data-testid="stPageLink-NavLink"] svg {{ display: none; }}
  /* 계정 버튼 */
  [data-testid="stPageLink-NavLink"][href="로그인"] {{
      background: {C['brand']} !important; border-radius: 7px;
      padding: 7px 10px !important; }}
  [data-testid="stPageLink-NavLink"][href="로그인"]:hover {{
      background: {C['brand_d']} !important; }}
  [data-testid="stPageLink-NavLink"][href="로그인"] p {{
      color: #fff !important; font-size: 13px !important; }}
  div[data-testid="stLayoutWrapper"]:has(.hdrmark)
      div[data-testid="stHorizontalBlock"] {{ gap: 2px; }}
  html, body, [class*="css"] {{ font-family: 'Malgun Gothic','맑은 고딕',sans-serif; }}

  /* 세션 브리지 iframe · 화면에 영향이 없도록 접는다 */
  iframe[title="st.iframe"] {{ height: 1px !important; opacity: 0;
      position: absolute; pointer-events: none; }}
  div[data-testid="stElementContainer"]:has(> iframe[title="st.iframe"]) {{
      height: 0 !important; margin: 0 !important; padding: 0 !important;
      overflow: visible; }}

  /* ---- 헤더 바 ---- */
  .hdrmark {{ display:none; }}
  .brandmark {{ display:flex; align-items:center; gap:8px; }}
  .brandmark .mk {{ width:30px; height:30px; border-radius:8px; flex:0 0 30px;
      background:linear-gradient(135deg,{C['brand']} 0%,{C['brand_d']} 100%);
      color:#fff; font-weight:800; font-size:13px;
      display:flex; align-items:center; justify-content:center; letter-spacing:-.5px; }}
  .brandmark .wm {{ font-weight:800; font-size:15px; color:{C['ink']};
      letter-spacing:-.3px; white-space:nowrap; }}
  .userchip {{ text-align:right; font-size:11.5px; color:{C['muted']};
      line-height:1.35; white-space:nowrap; }}
  .userchip b {{ color:{C['ink']}; font-size:12px; }}
  .userchip .cred {{ display:inline-block; background:{C['tint']};
      color:{C['brand_d']}; border-radius:20px; padding:1px 8px;
      font-size:10.5px; font-weight:700; }}

  .ptitle {{ border-bottom:2px solid {C['brand']}; padding-bottom:7px; margin-bottom:13px; }}
  .ptitle h1 {{ font-size:21px; margin:0; color:{C['ink']}; font-weight:700; letter-spacing:-.2px; }}
  .ptitle p {{ font-size:12.5px; margin:3px 0 0; color:{C['muted']}; }}

  .sec {{ font-size:13.5px; font-weight:700; color:{C['brand_d']}; background:{C['tint']};
      border-left:4px solid {C['brand']}; padding:6px 11px; border-radius:4px; margin:20px 0 9px; }}
  .sec small {{ color:{C['muted']}; font-weight:400; font-size:11px; margin-left:6px; }}

  .cards {{ display:flex; gap:9px; margin:8px 0 14px; flex-wrap:wrap; }}
  .kc {{ flex:1 1 165px; border:1px solid {C['line']}; border-radius:8px; padding:10px 13px;
      background:#fff; box-shadow:0 1px 2px rgba(30,27,51,.05); }}
  .kc .t {{ font-size:10.5px; color:{C['muted']}; margin:0 0 3px; letter-spacing:.2px; }}
  .kc .v {{ font-size:20px; font-weight:700; margin:0; line-height:1.15; color:{C['ink']}; }}
  .kc .v.sm {{ font-size:15px; }}
  .kc .n {{ font-size:10.5px; color:{C['muted']}; margin:4px 0 0; }}
  .panel {{ border:1px solid {C['line']}; border-radius:8px; padding:13px 15px;
      background:#fff; margin-bottom:10px; }}

  .bdg {{ display:inline-block; padding:2px 8px; border-radius:4px; font-size:11px;
      font-weight:700; color:#fff; }}
  .b-act {{ background:{C['high']}; }} .b-ina {{ background:{C['low']}; }}
  .b-na {{ background:#A8A4BE; }} .b-hold {{ background:{C['hold']}; }}

  .rt {{ width:100%; border-collapse:collapse; font-size:12px; }}
  .rt th {{ background:{C['soft']}; color:{C['ink']}; text-align:left; font-weight:700;
      padding:7px 9px; border-bottom:2px solid {C['line']}; font-size:11.5px; }}
  .rt td {{ padding:6px 9px; border-bottom:1px solid {C['line']}; color:{C['dark']};
      vertical-align:middle; }}
  .rt tr.hot td {{ background:{C['high_bg']}; }}
  .rt tr:hover td {{ background:{C['soft']}; }}
  .rt .mono {{ font-family:Consolas,monospace; font-size:11px; color:{C['muted']}; }}
  .rt .num {{ text-align:right; font-variant-numeric:tabular-nums; }}

  .hold {{ background:{C['hold_bg']}; border-left:4px solid {C['hold']}; padding:11px 15px;
      border-radius:5px; margin:9px 0; font-size:12.5px; }}
  .hold b {{ color:{C['hold']}; }}
  .warn {{ background:{C['med_bg']}; border-left:4px solid {C['med']}; padding:10px 14px;
      border-radius:5px; margin:9px 0; font-size:12px; }}
  .dummy {{ background:{C['high_bg']}; border:1.5px solid {C['high']}; color:{C['high']};
      padding:8px 12px; border-radius:6px; margin-bottom:12px; font-size:12px;
      font-weight:700; text-align:center; }}
  .note {{ font-size:11px; color:{C['muted']}; margin:4px 0 0; }}

  .struct {{ border:1px solid {C['line']}; border-radius:8px; padding:7px; background:#fff;
      text-align:center; }}
  .struct svg {{ max-width:100%; height:auto; }}

  .gw {{ margin-bottom:11px; }}
  .gl {{ font-size:11.5px; color:{C['dark']}; margin-bottom:3px; }}
  .gb {{ position:relative; height:9px; border-radius:5px;
      background:linear-gradient(90deg,#86EFAC 0%,#FDE68A 50%,#FCA5A5 100%); }}
  .gb i {{ position:absolute; top:-3px; width:2px; height:15px; border-radius:1px;
      background:{C['ink']}; }}
  .gb i.oor {{ background:{C['hold']}; }}
  .gs {{ display:flex; justify-content:space-between; font-size:9.5px; color:#A8A4BE;
      margin-top:2px; }}

  .mtx {{ width:100%; border-collapse:collapse; font-size:11.5px; table-layout:fixed; }}
  .mtx th {{ background:{C['soft']}; padding:6px; text-align:center;
      border:1px solid {C['line']}; font-size:11px; color:{C['muted']}; }}
  .mtx td {{ border:1px solid {C['line']}; padding:9px 6px; text-align:center; height:52px;
      vertical-align:middle; color:{C['muted']}; }}
  .mtx td.on {{ background:{C['high_bg']}; border:2px solid {C['high']}; color:{C['high']};
      font-weight:700; }}
  .mtx td .lab {{ display:block; font-size:13px; font-weight:700; margin-bottom:2px; }}

  .foot {{ margin-top:34px; padding:14px 16px; border-top:1px solid {C['line']};
      display:flex; justify-content:space-between; gap:18px; flex-wrap:wrap;
      font-size:11px; color:{C['muted']}; }}
  .foot b {{ color:{C['dark']}; display:block; margin-bottom:4px; font-size:11.5px; }}
  .foot .col {{ flex:1 1 190px; }}
  .foot .col div {{ line-height:1.8; }}

  .hero {{ border-radius:12px; padding:30px 34px; margin-bottom:16px; color:#fff;
      background:linear-gradient(120deg,{C['ink']} 0%,{C['brand_d']} 55%,{C['brand']} 100%); }}
  .hero h2 {{ font-size:32px; margin:0 0 2px; font-weight:800; letter-spacing:-.8px; }}
  .hero .lead {{ font-size:15px; color:{C['lav']}; font-weight:600; margin:0 0 12px;
      letter-spacing:-.2px; }}
  .hero p {{ font-size:13.5px; margin:0; color:#E4E0FB; max-width:660px; line-height:1.75; }}
  .hero .tag {{ display:inline-block; background:{C['accent']}; border-radius:20px;
      padding:3px 12px; font-size:11.5px; margin-bottom:12px; }}
  .fgrid {{ display:flex; gap:11px; flex-wrap:wrap; margin:10px 0; }}
  .fc {{ flex:1 1 235px; border:1px solid {C['line']}; border-radius:9px; padding:14px 16px;
      background:#fff; }}
  .fc .ic {{ font-size:19px; margin-bottom:7px; }}
  .fc h4 {{ margin:0 0 5px; font-size:13.5px; color:{C['ink']}; }}
  .fc p {{ margin:0; font-size:11.5px; color:{C['text']}; line-height:1.7; }}
  .price {{ display:flex; gap:11px; flex-wrap:wrap; }}
  .pc {{ flex:1 1 215px; border:1px solid {C['line']}; border-radius:10px; padding:16px 18px;
      background:#fff; }}
  .pc.on {{ border:2px solid {C['accent']}; background:{C['accent_bg']}; }}
  .pc .nm {{ font-size:12.5px; color:{C['muted']}; }}
  .pc .pr {{ font-size:24px; font-weight:700; color:{C['ink']}; margin:5px 0; }}
  .pc .pr small {{ font-size:12px; color:{C['muted']}; font-weight:400; }}
  .pc ul {{ margin:8px 0 0; padding-left:16px; font-size:11.5px; color:{C['text']};
      line-height:1.85; }}
  .steps {{ display:flex; gap:9px; flex-wrap:wrap; }}
  .stp {{ flex:1 1 150px; border:1px solid {C['line']}; border-radius:8px; padding:11px 13px;
      background:#fff; }}
  .stp .n {{ display:inline-block; width:20px; height:20px; line-height:20px;
      text-align:center; border-radius:50%; background:{C['brand']}; color:#fff;
      font-size:10.5px; font-weight:700; margin-bottom:6px; }}
  .stp h5 {{ margin:0 0 3px; font-size:12.5px; color:{C['ink']}; }}
  .stp p {{ margin:0; font-size:10.5px; color:{C['muted']}; line-height:1.6; }}
</style>
"""


def _esc(s) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ---------------------------------------------------------------- 뼈대
def setup(title: str, icon: str = "🧪", require_login: bool = False) -> None:
    st.set_page_config(page_title=f"{title} · {BRAND}", page_icon=icon,
                       layout="wide", initial_sidebar_state="collapsed")
    st.markdown(CSS, unsafe_allow_html=True)
    # localStorage에 담긴 세션 토큰을 복원한다. 새로고침을 넘기기 위함이다.
    from . import auth, store
    store.init_db()
    auth.restore_session()
    if require_login:
        auth.require_login()


NAV = [
    ("Home.py", "서비스 소개"),
    ("pages/2_단건_입력.py", "단건 입력"),
    ("pages/3_판정_결과.py", "판정 결과"),
    ("pages/4_보고서_생성.py", "보고서"),
    ("pages/5_분석_내역.py", "분석 내역"),
    ("pages/7_모델_정보.py", "모델 정보"),
    ("pages/6_마이페이지.py", "마이페이지"),
]


def navbar(active: str = "") -> None:
    """고정 헤더 바 · 로고(좌) + 텍스트 메뉴 + 계정 버튼(우).

    흰 배경 한 줄 바. 브랜드 설명 문구는 헤더에 두지 않고 서비스 소개
    페이지 본문으로 옮겼다.

    내비게이션은 st.page_link로 그린다. 순수 HTML <a>를 쓰면 전체 페이지
    리로드가 일어나 session_state의 로그인과 판정 결과가 사라진다.
    st.container()가 만드는 stLayoutWrapper를 :has()로 특정해 sticky를
    건다. 스크롤 컨테이너는 section[data-testid="stMain"]이다.
    활성 항목은 href 기준으로 표시한다 — Streamlit이 내보내는 href에는
    앞 슬래시가 없다(예 "단건_입력", 홈은 빈 문자열).
    """
    from . import auth
    u = auth.current_user()

    with st.container():
        st.markdown('<div class="hdrmark"></div>', unsafe_allow_html=True)
        cols = st.columns([1.5] + [0.82] * len(NAV) + [1.35, 0.72],
                          vertical_alignment="center")
        with cols[0]:
            st.markdown('<div class="brandmark"><div class="mk">EDC</div>'
                        '<div class="wm">Screening</div></div>',
                        unsafe_allow_html=True)
        for col, (path, label) in zip(cols[1:], NAV):
            with col:
                st.page_link(path, label=label)
        with cols[-2]:
            if u:
                st.markdown(f'<div class="userchip"><b>{_esc(u.name)}</b><br>'
                            f'<span class="cred">크레딧 {u.credits}</span></div>',
                            unsafe_allow_html=True)
            else:
                st.markdown('<div class="userchip">체험 모드</div>',
                            unsafe_allow_html=True)
        with cols[-1]:
            st.page_link("pages/1_로그인.py", label="로그아웃" if u else "로그인")

    NL = '[data-testid="stPageLink-NavLink"]'
    target = active if active else ""
    st.markdown(
        "<style>"
        f'{NL}[href="{target}"] p{{color:{C["brand"]} !important}}'
        f'{NL}[href="{target}"]{{border-bottom:2px solid {C["brand"]} !important;'
        f'border-radius:0 !important}}'
        "</style>", unsafe_allow_html=True)


def appbar(active: str = "") -> None:
    """navbar의 이전 이름. 호출부 호환용."""
    navbar(active)


def page_title(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="ptitle"><h1>{_esc(title)}</h1><p>{subtitle}</p></div>',
                unsafe_allow_html=True)


def footer() -> None:
    st.markdown(f"""
<div class="foot">
  <div class="col"><b>{BRAND}</b><div>
    Tox21 기반 QSAR 스크리닝<br>OECD QSAR 5원칙 대응<br>QMRF · QPRF 양식 산출</div></div>
  <div class="col"><b>산출물</b><div>
    Screening Report · 물질 단위<br>QPRF · 예측 단위 (켐토피아 양식)<br>QMRF · 모델 문서</div></div>
  <div class="col"><b>데이터 출처</b><div>
    Tox21 (NIH · EPA · FDA · NCATS)<br>PubChem BioAssay<br>구조 조회 · PubChem PUG REST</div></div>
  <div class="col"><b>고지</b><div>
    본 도구는 스크리닝 보조 도구이며<br>규제 판정을 대체하지 않습니다.<br>
    최종 판단은 전문가 검토가 필요합니다.</div></div>
</div>
<div class="note" style="text-align:center;margin-top:8px">
  MSBA Capstone · 켐토피아 협력 과제 · 박선하 · 윤민경
</div>""", unsafe_allow_html=True)


def dummy_banner(a: Optional[Assessment] = None) -> None:
    if a is None or a.is_dummy:
        st.markdown(
            '<div class="dummy">※ 더미 모델 · 예측 확률과 성능 지표는 실제 값이 아닙니다. '
            '적용범위 판정과 유사물질은 Tox21 7,039건 실제 계산입니다.</div>',
            unsafe_allow_html=True)


def disclaimer() -> None:
    st.markdown(
        '<div class="warn">본 도구는 <b>스크리닝 보조 도구</b>이며 규제 판정을 '
        '대체하지 않습니다. 검토 우선순위 결정을 지원하는 목적으로만 사용하고, '
        '최종 판단은 전문가 검토를 거쳐야 합니다.</div>', unsafe_allow_html=True)


def section(label: str, hint: str = "") -> None:
    tail = f"<small>{_esc(hint)}</small>" if hint else ""
    st.markdown(f'<div class="sec">{_esc(label)}{tail}</div>', unsafe_allow_html=True)


def panel(html: str) -> None:
    st.markdown(f'<div class="panel">{html}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- 컴포넌트
def cards(items: Sequence[tuple[str, str, str]], accent: Optional[str] = None) -> None:
    html = ['<div class="cards">']
    for i, (t, v, n) in enumerate(items):
        style = ""
        if i == 0 and accent in GRADE:
            fg, bg = GRADE[accent]
            style = f' style="border-color:{fg};background:{bg}"'
            v = f'<span style="color:{fg}">{v}</span>'
        cls = "v" if len(str(v)) <= 7 else "v sm"
        html.append(f'<div class="kc"{style}><p class="t">{t}</p>'
                    f'<p class="{cls}">{v}</p><p class="n">{n}</p></div>')
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def badge(label: str, muted: bool = False) -> str:
    if muted or label in (NO_INFO, "", None):
        return f'<span class="bdg b-na">{_esc(label or "—")}</span>'
    cls = {"Active": "b-act", "Inactive": "b-ina"}.get(label, "b-na")
    return f'<span class="bdg {cls}">{_esc(label)}</span>'


def grade_badge(grade: Optional[str], withheld: bool = False) -> str:
    if withheld:
        return '<span class="bdg b-hold">판정 보류</span>'
    fg, _ = GRADE.get(grade or "", ("#A8A4BE", ""))
    return f'<span class="bdg" style="background:{fg}">{_esc(grade or "—")}</span>'


def table(headers: Sequence[str], rows: Sequence[Sequence[str]],
          hot: Optional[Sequence[bool]] = None,
          widths: Optional[Sequence[str]] = None) -> None:
    """HTML 결과 테이블. markdown 테이블에는 색상 배지를 넣을 수 없다."""
    if widths:
        th = "".join(f'<th style="width:{w}">{h}</th>' for h, w in zip(headers, widths))
    else:
        th = "".join(f"<th>{h}</th>" for h in headers)
    body = []
    for i, r in enumerate(rows):
        cls = ' class="hot"' if hot and i < len(hot) and hot[i] else ""
        body.append(f"<tr{cls}>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>")
    st.markdown(f'<table class="rt"><thead><tr>{th}</tr></thead>'
                f'<tbody>{"".join(body)}</tbody></table>', unsafe_allow_html=True)


def structure(svg: str, caption: str = "") -> None:
    st.markdown(f'<div class="struct">{svg}</div>', unsafe_allow_html=True)
    if caption:
        st.markdown(f'<p class="note" style="text-align:center">{_esc(caption)}</p>',
                    unsafe_allow_html=True)


def gauge(label: str, value: float, lo: float, hi: float, oor: bool) -> str:
    span = hi - lo
    pct = 50.0 if span <= 0 else max(0.0, min(100.0, (value - lo) / span * 100.0))
    tail = (f' <span style="color:{C["hold"]};font-weight:700">범위 초과</span>'
            if oor else "")
    return (f'<div class="gw"><div class="gl">{_esc(label)} · <b>{value:,.2f}</b>'
            f'<span style="color:#A8A4BE"> (학습셋 {lo:,.1f} ~ {hi:,.1f})</span>{tail}</div>'
            f'<div class="gb"><i class="{"oor" if oor else ""}" style="left:{pct:.1f}%"></i>'
            f'</div><div class="gs"><span>{lo:,.1f}</span><span>{hi:,.1f}</span></div></div>')


def risk_matrix(a: Assessment) -> str:
    p, l = a.pathway_positive, a.lbd_positive

    def cell(on: bool, name: str, desc: str) -> str:
        return f'<td class="{"on" if on else ""}"><span class="lab">{name}</span>{desc}</td>'

    return ('<table class="mtx"><thead><tr><th style="width:23%"></th>'
            '<th>LBD 결합 양성</th><th>LBD 결합 음성</th></tr></thead><tbody>'
            '<tr><th>Pathway 반응 양성</th>'
            + cell(p and l, "High Risk", "두 신호 모두 확인")
            + cell(p and not l, "추가 검토", "비수용체 경로 가능성") + "</tr>"
            '<tr><th>Pathway 반응 음성</th>'
            + cell(not p and l, "Caution", "조건부 활성화 가능성")
            + cell(not p and not l, "낮은 주의", "두 신호 모두 음성") + "</tr></tbody></table>")


def analog_card(g, index: int) -> str:
    """유사물질 카드 · QPRF 3.3.나 7필드."""
    if g.correct is None:
        tag = '<span style="color:#A8A4BE">미산출</span>'
    else:
        col = C["low"] if g.correct else C["high"]
        tag = (f'<span style="color:{col};font-weight:700">'
               f'{"일치" if g.correct else "불일치"}</span>')
    self_tag = (' <span style="color:#A8A4BE;font-weight:400">· 입력 물질 자신</span>'
                if g.is_self else "")
    KEY = (f"flex:0 0 106px;color:{C['muted']};font-size:11px;"
           f"line-height:1.65;white-space:nowrap")
    VAL = f"flex:1 1 auto;font-size:11.5px;color:{C['dark']};line-height:1.65;min-width:0"

    def pair(k: str, v: str) -> str:
        return (f'<div style="display:flex;gap:4px">'
                f'<div style="{KEY}">{k}</div><div style="{VAL}">{v}</div></div>')

    return (
        f'<div style="border:1px solid {C["line"]};border-radius:8px;padding:10px 12px;'
        f'margin-bottom:7px;display:flex;gap:14px;align-items:center;background:#fff">'
        f'<div style="flex:0 0 120px;text-align:center">{g.svg}</div>'
        f'<div style="flex:1;min-width:0">'
        f'<div style="font-weight:700;color:{C["ink"]};font-size:12.5px;margin-bottom:6px">'
        f'{index}. {_esc(g.name or g.mol_id or "유사물질")}{self_tag}</div>'
        f'<div style="display:flex;gap:18px;flex-wrap:wrap">'
        f'<div style="flex:1 1 200px;min-width:0">'
        + pair("Tanimoto 유사도", f"<b>{g.similarity:.3f}</b>")
        + pair("실측 (Actual)", badge(g.actual))
        + pair("모델 예측 (OOF)", f"{_esc(g.predicted)} {tag}")
        + '</div><div style="flex:1 1 200px;min-width:0">'
        + pair("Label Confidence", _esc(g.label_confidence))
        + pair("Used in Model", "True" if g.in_training_set else "False")
        + pair("Reference", _esc(g.reference))
        + f'</div></div><div style="font-size:10.5px;color:#A8A4BE;margin-top:6px;'
          f'word-break:break-all">{_esc(g.smiles)}</div></div></div>')


def steps(items: Sequence[tuple[str, str, str]]) -> None:
    html = ['<div class="steps">']
    for n, t, d in items:
        html.append(f'<div class="stp"><span class="n">{n}</span>'
                    f'<h5>{_esc(t)}</h5><p>{d}</p></div>')
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def feature_cards(items: Sequence[tuple[str, str, str]]) -> None:
    html = ['<div class="fgrid">']
    for ic, t, d in items:
        html.append(f'<div class="fc"><div class="ic">{ic}</div>'
                    f'<h4>{_esc(t)}</h4><p>{d}</p></div>')
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)
