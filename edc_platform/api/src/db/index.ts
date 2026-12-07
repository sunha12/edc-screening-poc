/** SQLite 접근 계층
 *
 * Node 22.5+ 내장 node:sqlite를 쓴다. better-sqlite3는 네이티브 빌드가
 * 필요해 Node 24 환경에서 설치가 실패한다.
 *
 * 스키마는 PostgreSQL로 이식할 것을 전제로 작성했다. SQLite 고유 문법
 * (AUTOINCREMENT 등)만 바꾸면 그대로 옮겨진다.
 */
import { DatabaseSync } from "node:sqlite";
import fs from "node:fs";
import path from "node:path";
import { config } from "../config.js";

fs.mkdirSync(path.dirname(config.dbPath), { recursive: true });
export const db = new DatabaseSync(config.dbPath);

db.exec("PRAGMA foreign_keys = ON");
db.exec("PRAGMA journal_mode = WAL");

db.exec(`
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
CREATE INDEX IF NOT EXISTS ix_analyses_user ON analyses(user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS credit_ledger (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  created_at TEXT NOT NULL,
  delta      INTEGER NOT NULL,
  reason     TEXT NOT NULL,
  ref_id     INTEGER
);
CREATE INDEX IF NOT EXISTS ix_ledger_user ON credit_ledger(user_id, created_at DESC);

-- 문의 · 메일 발송은 연동하지 않았다. 여기 쌓아 두고 담당자가 확인한다.
-- user_id는 비로그인 문의를 받기 위해 NULL을 허용한다.
CREATE TABLE IF NOT EXISTS inquiries (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id    INTEGER REFERENCES users(id) ON DELETE SET NULL,
  created_at TEXT NOT NULL,
  kind       TEXT NOT NULL,
  email      TEXT NOT NULL,
  name       TEXT NOT NULL,
  org        TEXT,
  subject    TEXT NOT NULL,
  body       TEXT NOT NULL,
  handled    INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ix_inquiry_new ON inquiries(handled, created_at DESC);

-- 문의에 붙인 이미지. 화면 캡처가 대부분이라 크지 않다.
-- 파일로 떨어뜨리지 않고 BLOB으로 둔다. 백업이 DB 파일 하나로 끝나고
-- 경로·권한 문제가 없다. 용량이 커지면 오브젝트 스토리지로 옮긴다.
CREATE TABLE IF NOT EXISTS inquiry_files (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  inquiry_id INTEGER NOT NULL REFERENCES inquiries(id) ON DELETE CASCADE,
  name       TEXT NOT NULL,
  mime       TEXT NOT NULL,
  bytes      INTEGER NOT NULL,
  data       BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_inquiry_files ON inquiry_files(inquiry_id);

-- 문의 답변. 메일이 아니라 이 화면에서 주고받는다.
-- author_user_id는 계정이 지워져도 대화가 남도록 NULL을 허용하고,
-- 표시용 이름은 작성 시점 값을 따로 저장한다.
CREATE TABLE IF NOT EXISTS inquiry_replies (
  id             INTEGER PRIMARY KEY AUTOINCREMENT,
  inquiry_id     INTEGER NOT NULL REFERENCES inquiries(id) ON DELETE CASCADE,
  created_at     TEXT NOT NULL,
  author_user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
  author_name    TEXT NOT NULL,
  is_admin       INTEGER NOT NULL DEFAULT 0,
  body           TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_inquiry_replies ON inquiry_replies(inquiry_id, id);

-- 알림 읽음 표시. 알림 자체는 저장하지 않는다.
-- 미처리 문의·신규 가입처럼 이미 있는 데이터에서 그때그때 만들어 내고,
-- 여기에는 "누가 무엇을 읽었는지"만 남긴다. 알림을 따로 쌓으면 원본과
-- 어긋날 수 있다.
-- 보고서 요청 · **누가 왜 이 보고서를 원했는가**를 남긴다.
--
-- 고객의 검토 요청은 지금까지 문의(inquiries)로만 쌓였다. 판정 번호가 본문
-- 텍스트 안에 들어 있어 「이 물질 보고서가 요청된 적 있나」를 물을 수 없었다.
-- 여기에 한 줄씩 남겨 요청과 산출을 같은 자리에서 본다.
--
--   origin      'customer'   고객이 요청했다
--               'consultant' 컨설턴트가 직접 만들었다
--   generated_at 비어 있으면 아직 안 만든 요청이다
--
-- 요청자 이름을 따로 저장하는 이유는 계정이 지워져도 내역이 남아야 해서다.
CREATE TABLE IF NOT EXISTS report_requests (
  id             INTEGER PRIMARY KEY AUTOINCREMENT,
  analysis_id    INTEGER NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
  created_at     TEXT NOT NULL,
  origin         TEXT NOT NULL,
  requested_by   INTEGER REFERENCES users(id) ON DELETE SET NULL,
  requester_name TEXT NOT NULL,
  -- 고객이 고른 요청 항목 · 컨설턴트가 직접 만든 건은 비어 있다
  note           TEXT,
  inquiry_id     INTEGER REFERENCES inquiries(id) ON DELETE SET NULL,
  generated_at   TEXT,
  generated_by   INTEGER REFERENCES users(id) ON DELETE SET NULL,
  generator_name TEXT,
  -- 'screening' | 'qprf' | 'qprf:<endpoint>' (endpoint별 QPRF)
  generated_kind TEXT
);
CREATE INDEX IF NOT EXISTS ix_report_req ON report_requests(generated_at, id DESC);
CREATE INDEX IF NOT EXISTS ix_report_req_an ON report_requests(analysis_id);

-- 고객이 직접 실험해 가져온 실측값.
--
-- 왜 필요한가 · 학습 라벨(Tox21)은 공개 데이터고 ECHA 결론은 19건뿐이다.
-- 고객이 자기 물질을 **직접 재서** 가져온 값은 그 둘과 축이 또 다르면서
-- 수가 늘어난다. 모델을 재는 세 번째 기준이 되고, 나중에 재학습 자료가
-- 된다.
--
-- 판정 한 건에 여러 줄이 붙을 수 있다 — endpoint 를 나눠 재거나 시험법이
-- 다르면 각각 한 줄이다.
CREATE TABLE IF NOT EXISTS measurements (
  id             INTEGER PRIMARY KEY AUTOINCREMENT,
  analysis_id    INTEGER NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
  created_at     TEXT NOT NULL,
  submitted_by   INTEGER REFERENCES users(id) ON DELETE SET NULL,
  -- 계정이 지워져도 내역이 남아야 한다
  submitter_name TEXT NOT NULL,
  -- 'Active' | 'Inactive' · 고객이 받은 결론
  result         TEXT NOT NULL,
  -- 어느 경로를 쟀나. 비우면 EDC 전반에 대한 결론으로 본다.
  endpoint       TEXT,
  -- 시험법 · OECD TG 455 같은 것
  method         TEXT,
  -- 출처 · 보고서 번호 · 문헌
  source         TEXT,
  note           TEXT
);
CREATE INDEX IF NOT EXISTS ix_measure_an ON measurements(analysis_id);

CREATE TABLE IF NOT EXISTS notification_reads (
  user_id  INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  kind     TEXT NOT NULL,
  ref_id   INTEGER NOT NULL,
  read_at  TEXT NOT NULL,
  PRIMARY KEY (user_id, kind, ref_id)
);
`);

/** 마이그레이션 · 이미 만들어진 DB에도 컬럼을 더한다.
 *
 * CREATE TABLE IF NOT EXISTS는 기존 테이블을 고치지 않는다. 운영 중인 파일을
 * 지우지 않고 컬럼만 붙이기 위해 여기서 직접 확인한다.
 */
function addColumn(table: string, column: string, decl: string) {
  const cols = db.prepare(`PRAGMA table_info(${table})`).all() as Array<{ name: string }>;
  if (!cols.some((c) => c.name === column)) {
    db.exec(`ALTER TABLE ${table} ADD COLUMN ${column} ${decl}`);
  }
}

// 'user' | 'admin' · 관리자만 /admin 화면과 관리 API에 들어갈 수 있다
addColumn("users", "role", "TEXT NOT NULL DEFAULT 'user'");

// 'analyst' | 'consultant' | 'customer' · **분석 깊이**를 가른다.
//
// role 과 축이 다르다. role 은 계약·운영 권한(관리자인가)이고, tier 는 같은
// 분석 결과를 어느 수준까지 펼쳐 보이는가다. 한 사람이 관리자이면서 고객
// 화면을 볼 수도 있으므로 한 컬럼에 섞지 않는다.
//
//   analyst     모델 내부 · Feature · SHAP · 원시 진단
//   consultant  검토 대기함 · 물질별 근거 · 보고서 작성
//   customer    결과 요약 · 쉬운 설명 · 다음 조치
addColumn("users", "tier", "TEXT NOT NULL DEFAULT 'customer'");

// 만들어 낸 보고서 자체를 남긴다.
//
// 전에는 `generated_at` 에 **만들었다는 사실**만 적었다. 그러면 이미 만든
// 보고서를 다시 보려 해도 모델 서비스를 다시 불러 새로 그려야 하고, 그
// 사이 판정 양식이나 작성자 칸이 바뀌면 **그때 건넨 문서와 달라진다.**
// 제출 문서이므로 건넨 그대로가 남아야 한다.
addColumn("report_requests", "html", "TEXT");
addColumn("report_requests", "filename", "TEXT");
// 작성자 · 의뢰 기관 · 규제 목적 등 그때 채운 칸 (JSON)
addColumn("report_requests", "fields", "TEXT");

// 누가 올렸나 · 'customer' | 'consultant'.
//
// 이름이 아니라 **층위**를 남긴다. 실측을 읽는 쪽이 알아야 하는 것은
// 「누가」가 아니라 「고객이 직접 잰 값인가, 켐토피아가 대신 올린
// 값인가」다. 계정 이름은 사람이 바뀌면 뜻을 잃는다.
addColumn("measurements", "submitter_tier", "TEXT NOT NULL DEFAULT 'customer'");

export const now = () => new Date().toISOString().slice(0, 19);
