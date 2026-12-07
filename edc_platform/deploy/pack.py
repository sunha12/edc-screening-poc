# -*- coding: utf-8 -*-
"""서버에 올릴 묶음을 만든다.

**zip 이 아니라 tar 를 쓴다.** zip 은 파일명 인코딩을 항목마다 다르게
기록할 수 있어서, 한글 이름이 리눅스 `unzip` 에서 깨진다. 실제로 그 일이
났다 — `models/최종모델.json` 이 `ь╡ЬьвЕыкиыН╕.json` 으로 변했고, 모델
서비스가 사양 파일을 못 찾아 **조용히 더미 휴리스틱으로 물러섰다.**
점수가 나오니 화면만 봐서는 알 수 없었다.

tar 는 이름을 바이트 그대로 담아 그 문제가 없다.

묶기 전에 SQLite 의 WAL 을 본체로 합친다. 안 그러면 최근 자료가
`app.db-wal` 에만 있어서 **빈 DB 가 올라간다.**

담는 것 · edc_platform · edc_screening_app
빼는 것 · node_modules · .next · dist · __pycache__ · 백업 폴더
         (서버에서 npm ci · npm run build 로 다시 만든다)

실행 · python deploy/pack.py
"""
from __future__ import annotations

import pathlib
import tarfile
from datetime import datetime

ROOT = pathlib.Path(__file__).resolve().parents[2]   # 캡스톤/
SRC = ["edc_platform", "edc_screening_app"]
SKIP_DIR = {"node_modules", ".next", "dist", "__pycache__", ".git",
            ".pytest_cache", ".venv", "venv",
            "_backup_20261028", "models_rf_20261101"}
#: 모델을 교체할 때 남겨 두는 직전 판 — 로컬 보관용이라 서버로 보내지 않는다
SKIP_PREFIX = ("models_endpoints_이전_",)
SKIP_SUF = {".pyc", ".pyo"}
#: SQLite 동반 파일. 아래에서 본체로 합친 뒤라 담지 않는다.
#: `.env` 는 **비밀값이라 묶음에 넣지 않는다.** JWT 서명키와 외부 API
#: 키가 들어 있어, 묶음을 주고받는 것만으로 새어 나간다. 서버에는 이미
#: 있으므로 덮어쓸 일도 없다 — 모양은 `.env.example` 을 보면 된다.
SKIP_NAME = {"app.db-shm", "app.db-wal", ".env"}

DB = ROOT / "edc_platform" / "api" / "data" / "app.db"


def checkpoint_db() -> None:
    """WAL 을 본체로 합친다. **묶기 전에 반드시.**

    SQLite 가 WAL 모드라 최근에 쓴 것이 `app.db` 가 아니라 `app.db-wal`
    에 쌓여 있다. 동반 파일을 임시 파일로 보고 빼면 **빈 DB 만 올라간다.**

    실제로 그 일이 났다 — 서버에 9월자 빈 DB 가 올라가 시연 계정이
    하나도 없었고, 로그인이 안 되는 것을 보고서야 알았다. 데이터는
    168KB 짜리 WAL 안에 그대로 있었다.
    """
    if not DB.exists():
        print("  DB 없음 · 건너뜀")
        return
    import sqlite3

    con = sqlite3.connect(DB)
    con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    n_u = con.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    n_a = con.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]
    con.close()
    print(f"  DB 체크포인트 · 계정 {n_u}개 · 판정 {n_a}건")


def main() -> None:
    print("준비")
    checkpoint_db()
    out = ROOT / f"PoC_서버배포_{datetime.now():%Y%m%d_%H%M}.tar.gz"
    n = total = 0
    with tarfile.open(out, "w:gz") as tar:
        for root in SRC:
            for p in sorted((ROOT / root).rglob("*")):
                rel = p.relative_to(ROOT)
                if any(part in SKIP_DIR for part in rel.parts):
                    continue
                if any(part.startswith(SKIP_PREFIX) for part in rel.parts):
                    continue
                if p.is_dir() or p.suffix in SKIP_SUF or p.name in SKIP_NAME:
                    continue
                tar.add(p, arcname=rel.as_posix())
                n += 1
                total += p.stat().st_size

    print(f"{out.name}")
    print(f"  파일 {n:,}개 · 원본 {total / 1e6:.1f} MB "
          f"→ 압축 {out.stat().st_size / 1e6:.1f} MB")
    print()
    print("서버에 올리기")
    print(f"  scp -i <key> '{out.name}' ubuntu@<서버>:~/")
    print(f"  ssh -i <key> ubuntu@<서버> \"mkdir -p ~/edc && "
          f"tar xzf ~/{out.name} -C ~/edc\"")


if __name__ == "__main__":
    main()
