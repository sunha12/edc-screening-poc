# -*- coding: utf-8 -*-
"""로그인 세션 관리 — localStorage 연동

Streamlit session_state는 브라우저 새로고침을 넘기지 못한다. 그래서
세션 토큰을 브라우저 localStorage에 보관하고 페이지가 열릴 때 되읽는다.

왜 streamlit-local-storage를 쓰는가
----------------------------------
처음에는 components.v1.html로 iframe을 띄워 window.parent.localStorage를
읽고 ?s=<token>으로 부모 창을 이동시키려 했다. 저장은 되는데 이동이 막혔다.

  Unsafe attempt to initiate navigation for frame ... The frame attempting
  navigation of the top-level window is sandboxed, but the flag of
  'allow-top-navigation' ... is not set.

Streamlit 컴포넌트 iframe의 sandbox에는 allow-same-origin은 있고
allow-top-navigation은 없다. 부모의 localStorage를 읽고 쓸 수는 있지만
부모 창을 이동시킬 수 없어, 읽은 값을 Python으로 되돌릴 수단이 없다.

streamlit-local-storage는 양방향 커스텀 컴포넌트(Streamlit.setComponentValue)
라서 값을 Python으로 직접 돌려준다. 이 제약을 우회하는 정공법이다.

보안 고지
--------
PoC 수준이다. 토큰은 만료(7일)만 강제하고 기기 바인딩·회전·동시 세션
제한이 없다. localStorage는 XSS에 노출되며 로컬 HTTP 구간이라 전송 보호도
없다. 실서비스에서는 서명된 HttpOnly 쿠키나 외부 인증 제공자로 교체해야
한다.
"""
from __future__ import annotations

from typing import Optional

import streamlit as st

from . import store

LS_KEY = "edc_session"
MAX_LS_TRIES = 3   # 컴포넌트가 값을 보내올 때까지 재시도할 횟수


# ---------------------------------------------------------------- 저장소 핸들
def _ls():
    """LocalStorage 핸들. 세션당 하나만 만든다."""
    if "_ls_handle" not in st.session_state:
        try:
            from streamlit_local_storage import LocalStorage
            st.session_state["_ls_handle"] = LocalStorage(key="edc_ls")
        except Exception:  # noqa: BLE001 — 패키지가 없으면 기능만 꺼진다
            st.session_state["_ls_handle"] = None
    return st.session_state["_ls_handle"]


def _ls_get() -> Optional[str]:
    ls = _ls()
    if ls is None:
        return None
    try:
        v = ls.getItem(LS_KEY)
    except Exception:  # noqa: BLE001
        return None
    return v if isinstance(v, str) and v else None


def _ls_set(token: str) -> None:
    ls = _ls()
    if ls is None:
        return
    try:
        ls.setItem(LS_KEY, token, key="edc_ls_set")
    except Exception:  # noqa: BLE001
        pass


def _ls_del() -> None:
    ls = _ls()
    if ls is None:
        return
    try:
        ls.deleteItem(LS_KEY, key="edc_ls_del")
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------- 복원
def restore_session() -> Optional[store.User]:
    """페이지가 그려질 때마다 호출한다.

    로그인 상태면 토큰을 한 번만 localStorage에 심고, 아니면 localStorage를
    읽어 세션을 복원한다.
    """
    if st.session_state.get("user_id"):
        tok = st.session_state.get("session_token")
        if tok and not st.session_state.get("_ls_saved"):
            _ls_set(tok)
            st.session_state["_ls_saved"] = True
        return current_user()

    # streamlit-local-storage의 getItem은 첫 렌더에서 None을 돌려주고
    # 컴포넌트가 값을 보내온 다음 렌더에서야 값이 채워진다. 그래서 몇 번
    # 재시도한다. 세션당 한 번만 수행하므로 익명 방문자도 비용은 1회다.
    if st.session_state.get("_ls_checked"):
        return None

    token = _ls_get()
    if not token:
        tries = st.session_state.get("_ls_tries", 0)
        if tries < MAX_LS_TRIES:
            st.session_state["_ls_tries"] = tries + 1
            st.rerun()
        st.session_state["_ls_checked"] = True
        return None

    st.session_state["_ls_checked"] = True
    user = store.resolve_session(token)
    if user:
        st.session_state["user_id"] = user.id
        st.session_state["session_token"] = token
        st.session_state["_ls_saved"] = True
        st.rerun()          # 헤더와 본문을 로그인 상태로 다시 그린다
    else:
        _ls_del()           # 만료·위조 토큰은 지워 재시도 루프를 끊는다
    return None


def current_user() -> Optional[store.User]:
    uid = st.session_state.get("user_id")
    if not uid:
        return None
    u = store.get_user(int(uid))
    if u is None:                       # 계정이 삭제된 경우
        st.session_state.pop("user_id", None)
    return u


def set_user(user: store.User) -> None:
    """로그인 성공 처리. 상태만 세우고 저장은 다음 렌더에서 한다."""
    token = store.create_session(user.id)
    st.session_state["user_id"] = user.id
    st.session_state["session_token"] = token
    st.session_state["_ls_saved"] = False


def logout() -> None:
    store.destroy_session(st.session_state.get("session_token", ""))
    _ls_del()
    for k in ("user_id", "session_token", "_ls_saved", "_ls_checked", "_ls_tries",
              "assessment", "generated", "query", "input_type",
              "known_cas", "known_name", "analysis_id"):
        st.session_state.pop(k, None)


# ---------------------------------------------------------------- 가드
def require_login(message: str = "이 기능은 로그인이 필요합니다.") -> store.User:
    u = current_user()
    if u:
        return u
    st.warning(message, icon="🔒")
    c1, c2 = st.columns(2)
    if c1.button("로그인 · 회원가입", type="primary", use_container_width=True):
        st.switch_page("pages/1_로그인.py")
    if c2.button("서비스 소개 보기", use_container_width=True):
        st.switch_page("Home.py")
    st.stop()


def require_credits(n: int = 1) -> store.User:
    """크레딧이 부족하면 멈춘다. 건당 과금 전제."""
    u = require_login()
    if u.credits < n:
        st.error(f"크레딧이 부족합니다. 현재 {u.credits}건 · 필요 {n}건", icon="💳")
        st.caption("시연 환경에서는 마이페이지에서 크레딧을 충전할 수 있습니다.")
        if st.button("마이페이지로 이동", type="primary"):
            st.switch_page("pages/6_마이페이지.py")
        st.stop()
    return u
