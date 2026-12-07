# -*- coding: utf-8 -*-
"""로그인 · 회원가입

건당 과금 서비스이므로 계정이 필요하다. 분석 내역도 계정에 귀속된다.

보안 고지 · PoC 수준 인증이다. 상세는 core/store.py 참조.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import streamlit as st

from core import auth, store, ui

ui.setup("로그인")
ui.navbar("로그인")

u = auth.current_user()
if u:
    ui.page_title("로그인", f"{u.name}님으로 로그인되어 있습니다")
    ui.cards([
        ("계정", u.name, u.email),
        ("소속", u.org or "미입력", f"가입 {u.created_at[:10]}"),
        ("잔여 크레딧", f"{u.credits}건", "판정 1건 = 크레딧 1개"),
    ])
    c1, c2, c3 = st.columns(3)
    if c1.button("물질 판정하기", type="primary", use_container_width=True):
        st.switch_page("pages/2_단건_입력.py")
    if c2.button("분석 내역", use_container_width=True):
        st.switch_page("pages/5_분석_내역.py")
    if c3.button("로그아웃", use_container_width=True):
        auth.logout()
        st.rerun()
    ui.footer()
    st.stop()

ui.page_title("로그인 · 회원가입", "판정 내역을 계정에 보관하고 건당 크레딧으로 사용합니다")

tab_in, tab_up = st.tabs(["로그인", "회원가입"])

with tab_in:
    with st.form("login_form"):
        email = st.text_input("이메일", placeholder="name@company.com")
        pw = st.text_input("비밀번호", type="password")
        ok = st.form_submit_button("로그인", type="primary", use_container_width=True)
    if ok:
        try:
            user = store.login(email, pw)
        except ValueError as e:
            st.error(str(e), icon="🔒")
        else:
            # set_user가 localStorage 저장 컴포넌트를 렌더한다. 여기서 바로
            # switch_page를 하면 컴포넌트가 브라우저에 도달하기 전에 화면이
            # 바뀌어 토큰이 저장되지 않는다. rerun으로 한 번 그려준다.
            auth.set_user(user)
            st.rerun()

with tab_up:
    with st.form("signup_form"):
        c1, c2 = st.columns(2)
        s_email = c1.text_input("이메일", key="s_email", placeholder="name@company.com")
        s_name = c2.text_input("이름", key="s_name")
        s_org = st.text_input("소속 · 회사명 (선택)", key="s_org")
        c3, c4 = st.columns(2)
        s_pw = c3.text_input("비밀번호", type="password", key="s_pw",
                             help="10자 이상 · 대문자·소문자·숫자·기호 중 3종류 이상")
        s_pw2 = c4.text_input("비밀번호 확인", type="password", key="s_pw2")
        agree = st.checkbox(
            "본 도구가 스크리닝 보조 도구이며 규제 판정을 대체하지 않는다는 점에 동의합니다.")
        up = st.form_submit_button("가입하기", type="primary", use_container_width=True)
    if up:
        if s_pw != s_pw2:
            st.error("비밀번호가 일치하지 않습니다.")
        elif not agree:
            st.error("이용 조건에 동의해야 가입할 수 있습니다.")
        else:
            try:
                user = store.signup(s_email, s_name, s_pw, s_org)
            except ValueError as e:
                st.error(str(e))
            else:
                auth.set_user(user)
                st.rerun()

    st.markdown(
        '<div class="warn"><b>보안 고지</b> · 본 서비스는 연구 과제 PoC입니다. '
        '비밀번호는 PBKDF2-SHA256으로 해시해 저장하지만 이메일 인증·로그인 시도 제한·'
        'HTTPS 강제는 구현하지 않았습니다. <b>다른 서비스에서 쓰는 비밀번호를 '
        '재사용하지 마십시오.</b></div>', unsafe_allow_html=True)

ui.footer()
