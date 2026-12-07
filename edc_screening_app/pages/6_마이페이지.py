# -*- coding: utf-8 -*-
"""마이페이지 — 계정 · 크레딧 · 사용량"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import streamlit as st

from core import auth, store, ui

ui.setup("마이페이지")
ui.navbar("마이페이지")
ui.page_title("마이페이지", "계정 정보와 사용량을 확인합니다")

user = auth.require_login()
s = store.usage_summary(user.id)


def pct(n: int) -> str:
    return f"{n / s['n'] * 100:.0f}%" if s["n"] else "—"


ui.cards([
    ("잔여 크레딧", f"{user.credits}건", "판정 1건 = 크레딧 1개"),
    ("누적 판정", f"{s['n']}건", f"사용 크레딧 {s['used']}건"),
    ("가입일", user.created_at[:10], user.email),
    ("소속", user.org or "미입력", user.name),
])

ui.section("사용량")
ui.table(["구분", "건수", "권고 행동", "비중"],
         [[ui.grade_badge("High"), f"{s['high']}건", "즉시 정밀검토", pct(s["high"])],
          [ui.grade_badge("Medium"), f"{s['medium']}건", "축약 검토", pct(s["medium"])],
          [ui.grade_badge("Low"), f"{s['low']}건", "기록 보관", pct(s["low"])],
          [ui.grade_badge(None, withheld=True), f"{s['held']}건",
           "전문가 수동 검토 · 절감 효과 없음", pct(s["held"])]],
         widths=["14%", "13%", "43%", "30%"])

ui.section("크레딧 충전")
st.markdown(
    '<div class="warn"><b>결제는 연동되지 않았습니다.</b> 아래 버튼은 시연용으로 '
    '크레딧을 즉시 지급합니다. 실서비스에서는 결제 게이트웨이를 거쳐야 하며, '
    '단가는 켐토피아의 검토 시간·비용 정보를 반영해 산정할 예정입니다.</div>',
    unsafe_allow_html=True)
c1, c2, c3 = st.columns(3)
for col, n in zip((c1, c2, c3), (10, 50, 200)):
    if col.button(f"{n}건 충전 (시연)", use_container_width=True, key=f"top_{n}"):
        store.add_credits(user.id, n)
        st.success(f"크레딧 {n}건을 지급했습니다.")
        st.rerun()

ui.section("계정")
c1, c2 = st.columns([1, 2])
if c1.button("로그아웃", use_container_width=True):
    # logout이 localStorage를 비우는 컴포넌트를 렌더하므로 rerun으로 한 번
    # 그려준 뒤 이동한다.
    auth.logout()
    st.rerun()
c2.caption("비밀번호 변경·계정 삭제는 구현하지 않았습니다. PoC 범위 밖입니다.")

ui.footer()
