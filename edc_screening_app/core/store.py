# -*- coding: utf-8 -*-
"""로컬 저장소 — 회원 · 분석 내역 · 사용량

건당 과금 서비스를 전제로 회원 계정과 분석 내역을 둔다.

보안 수준에 대한 고지
--------------------
이 모듈은 PoC용이다. 비밀번호는 PBKDF2-SHA256으로 해시해 저장하지만
아래는 구현하지 않았다.

  · 이메일 인증 · 비밀번호 재설정
  · 로그인 시도 제한 · 계정 잠금
  · HTTPS 강제 · 세션 만료 · CSRF 방어
  · 결제 연동 (크레딧은 화면 표시용 숫자일 뿐이다)

실서비스로 올릴 때는 인증을 외부 인증 제공자나 검증된 라이브러리로
교체해야 한다. 로컬 SQLite 파일 하나에 저장되므로 파일 접근 권한이
곧 계정 접근 권한이다.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import secrets
import sqlite3
import datetime as dt
from dataclasses import dataclass
from typing import Any, Optional

_ROOT = pathlib.Path(__file__).resolve().parents[1]
DB_PATH = _ROOT / "data" / "app.db"

PBKDF2_ROUNDS = 240_000
SIGNUP_CREDITS = 20          # 가입 시 지급 크레딧 (시연용)
CREDIT_PER_ANALYSIS = 1


# ---------------------------------------------------------------- 연결
def _conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB_PATH, timeout=10)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = ON")
    return c


def init_db() -> None:
    with _conn() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            email       TEXT UNIQUE NOT NULL,
            name        TEXT NOT NULL,
            org         TEXT,
            pw_salt     TEXT NOT NULL,
            pw_hash     TEXT NOT NULL,
            credits     INTEGER NOT NULL DEFAULT 0,
            created_at  TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS analyses (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id      INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            created_at   TEXT NOT NULL,
            input_value  TEXT NOT NULL,
            input_type   TEXT NOT NULL,
            smiles       TEXT NOT NULL,
            inchikey     TEXT,
            cas          TEXT,
            name         TEXT,
            grade        TEXT,
            withheld     INTEGER NOT NULL DEFAULT 0,
            probability  REAL,
            ad_within    INTEGER,
            risk_flag    TEXT,
            n_active_nr  INTEGER,
            payload      TEXT NOT NULL,
            credits_used INTEGER NOT NULL DEFAULT 1
        );
        CREATE INDEX IF NOT EXISTS ix_analyses_user
            ON analyses(user_id, created_at DESC);
        CREATE TABLE IF NOT EXISTS sessions (
            token      TEXT PRIMARY KEY,
            user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            created_at TEXT NOT NULL,
            expires_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS ix_sessions_user ON sessions(user_id);
        """)


# ---------------------------------------------------------------- 비밀번호
def _hash(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt), PBKDF2_ROUNDS
    ).hex()


def _check(password: str, salt: str, expected: str) -> bool:
    return secrets.compare_digest(_hash(password, salt), expected)


def password_problem(password: str) -> Optional[str]:
    """비밀번호 요건. 통과하면 None."""
    if len(password) < 10:
        return "비밀번호는 10자 이상이어야 합니다."
    kinds = sum([
        any(c.islower() for c in password),
        any(c.isupper() for c in password),
        any(c.isdigit() for c in password),
        any(not c.isalnum() for c in password),
    ])
    if kinds < 3:
        return "영문 대문자·소문자·숫자·기호 중 3종류 이상을 포함해야 합니다."
    return None


# ---------------------------------------------------------------- 회원
@dataclass
class User:
    id: int
    email: str
    name: str
    org: Optional[str]
    credits: int
    created_at: str


def _row_to_user(r: sqlite3.Row) -> User:
    return User(id=r["id"], email=r["email"], name=r["name"], org=r["org"],
                credits=r["credits"], created_at=r["created_at"])


def signup(email: str, name: str, password: str, org: str = "") -> User:
    """회원 가입. 실패 시 ValueError."""
    email = email.strip().lower()
    if "@" not in email or "." not in email.split("@")[-1]:
        raise ValueError("이메일 형식이 올바르지 않습니다.")
    if not name.strip():
        raise ValueError("이름을 입력하십시오.")
    problem = password_problem(password)
    if problem:
        raise ValueError(problem)

    salt = secrets.token_hex(16)
    now = dt.datetime.now().isoformat(timespec="seconds")
    try:
        with _conn() as c:
            cur = c.execute(
                "INSERT INTO users (email,name,org,pw_salt,pw_hash,credits,created_at) "
                "VALUES (?,?,?,?,?,?,?)",
                (email, name.strip(), org.strip() or None, salt,
                 _hash(password, salt), SIGNUP_CREDITS, now))
            uid = cur.lastrowid
    except sqlite3.IntegrityError:
        raise ValueError("이미 가입된 이메일입니다.") from None
    return User(uid, email, name.strip(), org.strip() or None, SIGNUP_CREDITS, now)


def login(email: str, password: str) -> User:
    """로그인. 실패 시 ValueError.

    이메일 존재 여부를 구분해 알리지 않는다. 계정 열거를 막기 위해서다.
    """
    with _conn() as c:
        r = c.execute("SELECT * FROM users WHERE email = ?",
                      (email.strip().lower(),)).fetchone()
    if r is None or not _check(password, r["pw_salt"], r["pw_hash"]):
        raise ValueError("이메일 또는 비밀번호가 올바르지 않습니다.")
    return _row_to_user(r)


def get_user(user_id: int) -> Optional[User]:
    with _conn() as c:
        r = c.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return _row_to_user(r) if r else None


def add_credits(user_id: int, n: int) -> int:
    with _conn() as c:
        c.execute("UPDATE users SET credits = credits + ? WHERE id = ?", (n, user_id))
        r = c.execute("SELECT credits FROM users WHERE id = ?", (user_id,)).fetchone()
    return int(r["credits"]) if r else 0


# ---------------------------------------------------------------- 세션
SESSION_DAYS = 7


def create_session(user_id: int, days: int = SESSION_DAYS) -> str:
    """세션 토큰 발급. 브라우저 localStorage에 보관해 새로고침을 넘긴다.

    보안 고지 · 토큰은 만료만 강제하고 기기 바인딩·재발급·동시 세션 제한은
    구현하지 않았다. 전송 구간도 로컬 HTTP다. PoC 범위다.
    """
    token = secrets.token_urlsafe(32)
    now = dt.datetime.now()
    with _conn() as c:
        c.execute("DELETE FROM sessions WHERE expires_at < ?",
                  (now.isoformat(timespec="seconds"),))
        c.execute("INSERT INTO sessions (token,user_id,created_at,expires_at) "
                  "VALUES (?,?,?,?)",
                  (token, user_id, now.isoformat(timespec="seconds"),
                   (now + dt.timedelta(days=days)).isoformat(timespec="seconds")))
    return token


def resolve_session(token: str) -> Optional[User]:
    """토큰 → 사용자. 만료·위조·삭제된 토큰이면 None."""
    if not token:
        return None
    with _conn() as c:
        r = c.execute(
            "SELECT u.* FROM sessions s JOIN users u ON u.id = s.user_id "
            "WHERE s.token = ? AND s.expires_at >= ?",
            (token, dt.datetime.now().isoformat(timespec="seconds"))).fetchone()
    return _row_to_user(r) if r else None


def destroy_session(token: str) -> None:
    if token:
        with _conn() as c:
            c.execute("DELETE FROM sessions WHERE token = ?", (token,))


# ---------------------------------------------------------------- 분석 내역
def save_analysis(user_id: int, assessment: Any, input_value: str,
                  input_type: str) -> int:
    """판정 결과를 내역에 남기고 크레딧을 차감한다."""
    a = assessment
    ident = a.identity
    payload = {
        "smiles": ident.smiles,
        "overall_label": a.overall_label,
        "overall_probability": a.overall_probability,
        "grade": a.grade,
        "withheld": a.withheld,
        "t_low": a.t_low, "t_high": a.t_high,
        "endpoints": [
            {"endpoint": e.endpoint, "shorthand": e.shorthand, "label": e.label,
             "probability": e.probability, "is_lbd": e.is_lbd}
            for e in a.endpoints],
        "ad": {
            "within": a.ad.within,
            "failed": a.ad.failed_methods(),
            "max_similarity": a.ad.max_similarity,
            "similarity_threshold": a.ad.similarity_threshold,
            "leverage": a.ad.leverage,
            "leverage_threshold": a.ad.leverage_threshold,
            "out_of_range": a.ad.out_of_range,
            "reasons": a.ad.reason_sentences(),
        },
        "risk_flag": list(a.risk_flag),
        "is_dummy": a.is_dummy,
    }
    now = dt.datetime.now().isoformat(timespec="seconds")
    with _conn() as c:
        cur = c.execute(
            "INSERT INTO analyses (user_id,created_at,input_value,input_type,smiles,"
            "inchikey,cas,name,grade,withheld,probability,ad_within,risk_flag,"
            "n_active_nr,payload,credits_used) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (user_id, now, input_value[:400], input_type, ident.smiles,
             ident.inchikey, ident.cas, ident.chemical_name,
             a.grade, int(a.withheld), a.overall_probability, int(a.ad.within),
             a.risk_flag[0] if not a.withheld else None, a.n_active_nr,
             json.dumps(payload, ensure_ascii=False), CREDIT_PER_ANALYSIS))
        c.execute("UPDATE users SET credits = MAX(credits - ?, 0) WHERE id = ?",
                  (CREDIT_PER_ANALYSIS, user_id))
        return int(cur.lastrowid)


def list_analyses(user_id: int, limit: int = 200, grade: Optional[str] = None,
                  query: str = "") -> list[dict]:
    sql = "SELECT * FROM analyses WHERE user_id = ?"
    args: list[Any] = [user_id]
    if grade == "판정 보류":
        sql += " AND withheld = 1"
    elif grade:
        sql += " AND withheld = 0 AND grade = ?"
        args.append(grade)
    if query.strip():
        sql += " AND (COALESCE(name,'') LIKE ? OR COALESCE(cas,'') LIKE ? OR smiles LIKE ?)"
        like = f"%{query.strip()}%"
        args += [like, like, like]
    sql += " ORDER BY created_at DESC, id DESC LIMIT ?"
    args.append(limit)
    with _conn() as c:
        rows = c.execute(sql, args).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["payload"] = json.loads(d["payload"])
        out.append(d)
    return out


def get_analysis(user_id: int, analysis_id: int) -> Optional[dict]:
    with _conn() as c:
        r = c.execute("SELECT * FROM analyses WHERE id = ? AND user_id = ?",
                      (analysis_id, user_id)).fetchone()
    if r is None:
        return None
    d = dict(r)
    d["payload"] = json.loads(d["payload"])
    return d


def delete_analysis(user_id: int, analysis_id: int) -> bool:
    with _conn() as c:
        cur = c.execute("DELETE FROM analyses WHERE id = ? AND user_id = ?",
                        (analysis_id, user_id))
    return cur.rowcount > 0


def usage_summary(user_id: int) -> dict:
    with _conn() as c:
        r = c.execute(
            "SELECT COUNT(*) n, COALESCE(SUM(credits_used),0) used, "
            "SUM(CASE WHEN withheld=1 THEN 1 ELSE 0 END) held, "
            "SUM(CASE WHEN withheld=0 AND grade='High' THEN 1 ELSE 0 END) high, "
            "SUM(CASE WHEN withheld=0 AND grade='Medium' THEN 1 ELSE 0 END) medium, "
            "SUM(CASE WHEN withheld=0 AND grade='Low' THEN 1 ELSE 0 END) low, "
            "MIN(created_at) first, MAX(created_at) last "
            "FROM analyses WHERE user_id = ?", (user_id,)).fetchone()
    d = {k: (r[k] or 0) for k in ("n", "used", "held", "high", "medium", "low")}
    d["first"], d["last"] = r["first"], r["last"]
    return d


# ---------------------------------------------------------------- 시연 계정
DEMO_EMAIL = "demo@chemtopia.test"


def ensure_demo_user() -> User:
    """시연용 계정. 없으면 만든다.

    비밀번호는 소스에 두지 않고 환경변수 ``EDC_DEMO_PASSWORD`` 로 받는다.
    넣지 않으면 만들지 않는다. 시연 전용이며 운영에서는 호출하지 않는다.
    """
    demo_password = os.environ.get("EDC_DEMO_PASSWORD", "")
    if not demo_password:
        raise ValueError(
            "시연 계정을 쓰려면 환경변수 EDC_DEMO_PASSWORD 를 넣어 주십시오."
        )
    init_db()
    with _conn() as c:
        r = c.execute("SELECT * FROM users WHERE email = ?", (DEMO_EMAIL,)).fetchone()
    if r:
        u = _row_to_user(r)
        if u.credits < 5:
            add_credits(u.id, 50)
            u = get_user(u.id) or u
        return u
    return signup(DEMO_EMAIL, "시연 계정", demo_password, "(주) 켐토피아")
