# POC 스키마 설계 · 조직과 크레딧

2026-10-12 · [POC_화면정의서.md](POC_화면정의서.md) 의 후속

화면 정의서가 요구하는 데이터 구조를 정한다. **기존 개인 계정 데이터를 깨뜨리지
않는 것**이 제약이다. 운영 중인 `data/app.db` 를 지우지 않고 컬럼을 더하는
현재 방식(`addColumn()`)을 따른다.

## 1. 지금 구조의 문제

| | 현재 | 왜 안 되나 |
|---|---|---|
| 조직 | `users.org TEXT` 자유 입력 | 같은 회사를 「○○화학」「(주)○○화학」으로 적으면 다른 조직이 된다. 계약·크레딧을 붙일 대상이 없다 |
| 크레딧 | `users.credits` 개인별 | 담당자가 바뀌면 잔량이 그 사람 계정에 남는다. 조직 단위 정산이 불가능하다 |
| 역할 | `role: 'user' \| 'admin'` | 고객사 관리자와 구성원을 가를 수 없다 |
| 초대 | 없음 | 고객사 구성원을 추가할 경로가 없다 |

### 1.1 차감 로직에 결함이 있다

`routes/assess.ts:40`

```sql
UPDATE users SET credits = MAX(credits + ?, 0) WHERE id = ?
```

**`MAX(…, 0)` 이 잔량을 0 에서 멈추는데 원장에는 전액이 기록된다.** 잔량이
2건인데 3건을 차감하면 잔량은 0, 원장은 −3 이 되어 **원장 합과 잔액이
영구히 어긋난다.**

지금은 호출 전에 `if (u.credits < cost)` 로 막고 있어서 드러나지 않는다.
하지만 그 검사와 차감 사이에 다른 요청이 끼면(동시 분석 2건) 통과한 뒤 음수가
되고, 그때 조용히 잘린다. 조직 단위 정산에서는 이 어긋남이 그대로 돈 문제가 된다.

**고칠 것** · 클램프를 없애고 조건부 갱신으로 바꾼다. 잔량이 모자라면 0행이
갱신되고, 그걸로 실패를 판정한다.

```sql
UPDATE credit_accounts SET balance = balance + :delta
 WHERE id = :account_id AND balance + :delta >= 0
```

---

## 2. 크레딧을 어디에 둘 것인가

두 방식을 검토했다.

### 방식 A · `organizations.credits` 와 `users.credits` 를 함께 둔다

변경이 작다. 조직 소속이면 조직 잔량을, 아니면 개인 잔량을 깎는다.

**쓰지 않는다.** 차감 경로가 둘로 갈라진다. 원장도 `user_id` 와 `org_id` 중
하나만 채워진 행이 섞인다. 잔액을 맞추는 코드와 질의를 모든 화면에서 두 번
쓰게 되고, 한쪽만 고치는 실수가 나온다.

### 방식 B · 크레딧 계정을 따로 둔다 — **채택**

`credit_accounts` 하나를 두고, 사용자와 조직이 각각 그것을 가리킨다.
원장은 **항상** 계정을 가리킨다.

```
users ──account_id──┐
                    ├──► credit_accounts ◄──account_id── organizations
users ──org_id──────┘           ▲
                                │ account_id
                          credit_ledger
```

차감이 한 경로다.

```
유효 계정 = 사용자가 조직에 속하면 조직 계정, 아니면 개인 계정
```

마이그레이션도 기계적이다 — 기존 사용자마다 개인 계정을 만들고 `credits` 를
옮기면 끝난다.

---

## 3. 바뀐 스키마

새로 만드는 것은 셋, 컬럼을 더하는 것은 셋이다.

### 3.1 신설 · `credit_accounts`

```sql
CREATE TABLE IF NOT EXISTS credit_accounts (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  kind       TEXT NOT NULL CHECK (kind IN ('user','org')),
  balance    INTEGER NOT NULL DEFAULT 0 CHECK (balance >= 0),
  created_at TEXT NOT NULL
);
```

`balance` 는 원장 합의 **캐시**다. 진실은 원장이다 — 7절의 대조 질의로 확인한다.
`CHECK (balance >= 0)` 로 음수를 DB 수준에서 막는다. 1.1 의 결함이 다시
들어오면 여기서 터진다.

### 3.2 신설 · `organizations`

```sql
CREATE TABLE IF NOT EXISTS organizations (
  id            INTEGER PRIMARY KEY AUTOINCREMENT,
  name          TEXT NOT NULL,
  account_id    INTEGER NOT NULL REFERENCES credit_accounts(id),
  contract_from TEXT,
  contract_to   TEXT,
  created_at    TEXT NOT NULL,
  created_by    INTEGER REFERENCES users(id) ON DELETE SET NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_org_name ON organizations(name);
```

**상태 컬럼을 두지 않는다.** 화면의 「정상·소진임박·소진·만료」는 계약 기간과
잔량에서 **계산된다.** 컬럼으로 저장하면 날짜가 지나도 갱신되지 않아 틀린 값이
남는다(배치를 돌려야 맞는데 POC 에 배치가 없다).

```
만료      contract_to < 오늘
소진      balance = 0
소진임박  소진율 >= 설정값(기본 0.8)
정상      그 외
```

### 3.3 신설 · `invites`

```sql
CREATE TABLE IF NOT EXISTS invites (
  id               INTEGER PRIMARY KEY AUTOINCREMENT,
  org_id           INTEGER NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
  email            TEXT NOT NULL,
  role             TEXT NOT NULL DEFAULT 'org_member'
                     CHECK (role IN ('org_admin','org_member')),
  token_hash       TEXT NOT NULL UNIQUE,
  created_by       INTEGER REFERENCES users(id) ON DELETE SET NULL,
  created_at       TEXT NOT NULL,
  expires_at       TEXT NOT NULL,
  accepted_at      TEXT,
  accepted_user_id INTEGER REFERENCES users(id) ON DELETE SET NULL
);
CREATE INDEX IF NOT EXISTS ix_invites_org ON invites(org_id, accepted_at);
```

**토큰을 해시로 저장한다.** 원문을 넣으면 DB 를 보는 사람이 남의 초대를 쓸 수
있다. 비밀번호와 같은 이유다. 발급 시 한 번만 원문을 돌려주고 보관하지 않는다.

수락 여부는 `accepted_at` 의 NULL 여부로 판정한다. 별도 상태 컬럼을 두면
두 값이 어긋날 수 있다.

### 3.4 변경 · `users`

```sql
ALTER TABLE users ADD COLUMN account_id INTEGER REFERENCES credit_accounts(id);
ALTER TABLE users ADD COLUMN org_id     INTEGER REFERENCES organizations(id);
ALTER TABLE users ADD COLUMN active     INTEGER NOT NULL DEFAULT 1;
-- role 은 이미 있다. 값 집합만 바꾼다
```

| 컬럼 | 뜻 | NULL |
|---|---|---|
| `account_id` | 개인 계정. **모든 사용자가 하나씩 갖는다** | 마이그레이션 후 불가 |
| `org_id` | 소속 조직 | 개인·운영자는 NULL |
| `active` | 비활성 처리. 삭제하지 않는다 | |
| `role` | `staff` · `org_admin` · `org_member` · `individual` | |
| `credits` | **쓰지 않는다.** 아래 참고 | |
| `org` | 표시용 자유 입력. `org_id` 와 무관 | |

`credits` 와 `org` 를 **지우지 않는다.** SQLite 에서 컬럼을 떨어뜨리면 되돌릴
수 없고, 구버전 코드가 남아 있으면 바로 깨진다. 값을 옮긴 뒤 코드에서 참조만
끊고, 운영이 안정된 다음 단계에서 제거한다.

> `org` 는 계속 쓴다 — 개인 사용자가 가입할 때 적는 회사명이다. 계약과 무관한
> 표시용이고, 화면 정의서 A-03 에 그 점을 적었다.

역할 값 제약은 `addColumn` 으로 넣을 수 없다(SQLite 는 기존 컬럼에 CHECK 를
추가하지 못한다). **쓰기 지점에서 검사**하고, 7절 대조 질의로 이상값을 찾는다.

### 3.5 변경 · `credit_ledger`

```sql
ALTER TABLE credit_ledger ADD COLUMN account_id    INTEGER REFERENCES credit_accounts(id);
ALTER TABLE credit_ledger ADD COLUMN actor_user_id INTEGER REFERENCES users(id) ON DELETE SET NULL;
ALTER TABLE credit_ledger ADD COLUMN note          TEXT;
CREATE INDEX IF NOT EXISTS ix_ledger_account ON credit_ledger(account_id, created_at DESC);
```

| 컬럼 | 왜 필요한가 | 쓰는 화면 |
|---|---|---|
| `account_id` | 원장이 가리키는 계정 | O-04 · D-06 |
| `actor_user_id` | **누가** 일으켰나. 조직 계정은 구성원 여럿이 쓴다 | O-04 「이연구 · 분석 3건」 |
| `note` | 충전 사유. 어느 계약·입금에 대응하는지 | D-06 충전 사유 필수 |

기존 `user_id` 는 남긴다. 마이그레이션에서 `account_id` 를 채운 뒤 코드는
`account_id` 만 쓴다.

### 3.6 변경 · `analyses`

```sql
ALTER TABLE analyses ADD COLUMN org_id INTEGER REFERENCES organizations(id);
CREATE INDEX IF NOT EXISTS ix_analyses_org ON analyses(org_id, created_at DESC);
```

조직 범위 조회(S-04 토글 · O-03 집계)를 위한 비정규화다. `user_id → users.org_id`
로 조인해도 같은 결과가 나오지만, **그때의 소속**을 남겨야 한다. 사람이 조직을
옮기면 조인 결과가 과거까지 바뀌어 정산 이력이 흔들린다.

**분석 시점의 소속을 적어 둔다.** 개인이 돌린 건은 NULL 이다.

---

## 4. 마이그레이션

순서를 지켜야 한다. 각 단계는 **여러 번 돌려도 같은 결과**가 되게 쓴다
(기존 `addColumn()` 과 같은 성질).

| 단계 | 하는 일 | 되돌릴 수 있나 |
|---|---|---|
| 1 | `credit_accounts` · `organizations` · `invites` 생성 | ● 테이블만 지우면 된다 |
| 2 | `users` 에 `account_id` · `org_id` · `active` 컬럼 추가 | ◐ 컬럼은 남는다 |
| 3 | 기존 사용자마다 개인 계정 생성 + `credits` 이관 | ● 계정 삭제로 복구 |
| 4 | `credit_ledger` 컬럼 추가 + `account_id` 채우기 | ◐ |
| 5 | `role` 값 변환 `user→individual` · `admin→staff` | ● 역변환 가능 |
| 6 | `analyses.org_id` 추가 (기존은 NULL 유지) | ◐ |
| 7 | 대조 질의로 검증 (7절) | — |
| 8 | 코드 전환 — 차감·조회를 계정 기준으로 | |

### 3단계 · 개인 계정 생성

```sql
-- 계정이 없는 사용자마다 하나씩
INSERT INTO credit_accounts (kind, balance, created_at)
SELECT 'user', u.credits, u.created_at
  FROM users u WHERE u.account_id IS NULL;
```

SQLite 는 `INSERT … SELECT` 에서 각 행의 새 id 를 되돌려주지 않는다.
**사용자마다 한 건씩 넣고 `lastInsertRowid` 로 연결한다.** 수백~수천 건이므로
루프로 충분하다.

```ts
const rows = db.prepare("SELECT id, credits, created_at FROM users WHERE account_id IS NULL").all();
for (const u of rows) {
  const acc = db.prepare(
    "INSERT INTO credit_accounts (kind,balance,created_at) VALUES ('user',?,?)",
  ).run(u.credits, u.created_at);
  db.prepare("UPDATE users SET account_id = ? WHERE id = ?")
    .run(Number(acc.lastInsertRowid), u.id);
}
```

이관 후 **`users.credits` 를 0 으로 만들지 않는다.** 코드가 아직 그것을 읽을
수 있고, 0 으로 덮으면 문제가 생겼을 때 원본이 없다. 읽기만 끊는다.

### 4단계 · 원장 연결

```sql
UPDATE credit_ledger
   SET account_id = (SELECT account_id FROM users WHERE users.id = credit_ledger.user_id),
       actor_user_id = user_id
 WHERE account_id IS NULL;
```

기존 원장은 전부 개인 행위이므로 `actor_user_id = user_id` 가 맞다.

### 5단계 · 역할 변환

```sql
UPDATE users SET role = 'individual' WHERE role = 'user';
UPDATE users SET role = 'staff'      WHERE role = 'admin';
```

**같이 고쳐야 하는 코드가 있다.** `routes/admin.ts:83` 이 신규 가입을
`WHERE role = 'user'` 로 뽑는다. 변환 후 이 조건은 **아무 행도 맞히지 않는다.**
조용히 빈 목록이 되므로 반드시 함께 바꾼다.

```
WHERE role = 'user'  →  WHERE role IN ('individual','org_admin','org_member')
```

`api/src/auth.ts:96` 의 `if (u.role !== "admin")` 도 `!== "staff"` 로 바꾼다.
그러지 않으면 **운영자가 관리자 화면에서 잠긴다.**

---

## 5. 차감 로직

### 유효 계정 결정

```sql
SELECT COALESCE(o.account_id, u.account_id) AS account_id,
       u.org_id
  FROM users u
  LEFT JOIN organizations o ON o.id = u.org_id
 WHERE u.id = ?
```

조직에 속하면 조직 계정, 아니면 개인 계정이다. 분기가 질의 안에서 끝나므로
애플리케이션 코드에 `if` 가 생기지 않는다.

### 차감 — 조건부 갱신 하나로

```ts
function spend(accountId: number, cost: number, actorUserId: number,
               reason: string): number | null {
  const r = db.prepare(
    "UPDATE credit_accounts SET balance = balance - ? " +
    " WHERE id = ? AND balance >= ?",
  ).run(cost, accountId, cost);
  if (r.changes === 0) return null;          // ← 잔량 부족. 조용히 깎지 않는다
  const led = db.prepare(
    "INSERT INTO credit_ledger (account_id,actor_user_id,created_at,delta,reason) " +
    "VALUES (?,?,?,?,?)",
  ).run(accountId, actorUserId, now(), -cost, reason);
  return Number(led.lastInsertRowid);
}
```

`WHERE balance >= cost` 가 검사와 차감을 **한 문장**으로 만든다. 1.1 의
경쟁 상태가 사라진다 — 두 요청이 동시에 와도 하나만 성공한다.

`changes === 0` 이면 402 를 돌려주고 원장에 아무것도 남기지 않는다.

### 계약 만료 검사

차감 전에 본다. 화면(S-01)에서도 막지만 서버가 최종이다.

```sql
SELECT 1 FROM organizations
 WHERE id = ? AND (contract_to IS NULL OR contract_to >= date('now'))
```

### 고쳐야 하는 호출 지점

| 파일·줄 | 지금 | 바꿀 것 |
|---|---|---|
| `routes/assess.ts:40` | `UPDATE users SET credits = MAX(…,0)` | `spend()` |
| `routes/assess.ts:76` | `if (u.credits < cost)` | 제거 — `spend()` 가 판정 |
| `routes/assess.ts:137` | `ref_id` 사후 채움 | 그대로 |
| `routes/analyses.ts:170` | 삭제 시 `ref_id` 끊기 | `account_id` 기준으로 |
| `routes/analyses.ts:185` | 환입 기록 | `spend()` 의 음수 호출로 통일 |
| `routes/admin.ts:333` | 운영자 충전 | 계정 기준 + `note` 필수 |
| `routes/auth.ts:61` | 가입 보너스 | 개인 계정 생성 직후 적립 |

---

## 6. 권한 질의

화면이 쓰는 범위를 질의로 고정한다. 애플리케이션에서 역할을 보고 분기하지 않고,
**범위를 질의에 넣는다.** 빠뜨리면 남의 데이터가 보인다.

| 보려는 것 | 조건 |
|---|---|
| 본인 분석 | `user_id = :me` |
| 조직 전체 분석 (`org_admin`) | `org_id = :my_org` |
| 전체 (`staff`) | 조건 없음 |

```ts
function analysisScope(u: Session): { sql: string; args: unknown[] } {
  if (u.role === "staff") return { sql: "1=1", args: [] };
  if (u.role === "org_admin" && u.orgId)
    return { sql: "org_id = ?", args: [u.orgId] };
  return { sql: "user_id = ?", args: [u.id] };
}
```

상세 조회(S-02)도 같은 조건을 **WHERE 에 붙인다.** id 로 먼저 읽고 나중에
권한을 비교하면, 존재 여부가 응답 시간으로 새어 나간다.

---

## 7. 정합성 검사

마이그레이션 직후와 배포 후 주기적으로 돌린다. 하나라도 행이 나오면 결함이다.

```sql
-- ① 개인 계정이 없는 사용자
SELECT id, email FROM users WHERE account_id IS NULL;

-- ② 원장 합과 잔액이 어긋난 계정  ← O-04 가 화면에 띄우는 것
SELECT a.id, a.kind, a.balance, COALESCE(SUM(l.delta),0) AS ledger_sum
  FROM credit_accounts a
  LEFT JOIN credit_ledger l ON l.account_id = a.id
 GROUP BY a.id
HAVING a.balance <> COALESCE(SUM(l.delta),0);

-- ③ 역할 이상값
SELECT DISTINCT role FROM users
 WHERE role NOT IN ('staff','org_admin','org_member','individual');

-- ④ 소속이 없는 조직 역할 · 소속이 있는 개인 역할
SELECT id, email, role, org_id FROM users
 WHERE (role IN ('org_admin','org_member') AND org_id IS NULL)
    OR (role IN ('individual','staff')     AND org_id IS NOT NULL);

-- ⑤ 관리자가 없는 조직  ← O-02 가 막는 상황
SELECT o.id, o.name FROM organizations o
 WHERE NOT EXISTS (SELECT 1 FROM users u
                    WHERE u.org_id = o.id AND u.role = 'org_admin' AND u.active = 1);

-- ⑥ 소속과 분석 기록의 조직이 어긋난 건 (이동 전 기록이면 정상)
SELECT a.id, a.org_id, u.org_id FROM analyses a
  JOIN users u ON u.id = a.user_id
 WHERE a.org_id IS NOT NULL AND u.org_id IS NOT NULL AND a.org_id <> u.org_id;

-- ⑦ 계정을 가리키지 않는 원장
SELECT id FROM credit_ledger WHERE account_id IS NULL;
```

②가 가장 중요하다. 1.1 의 결함이 남아 있거나 새 코드가 원장 없이 잔액을
고치면 여기서 잡힌다.

⑥은 **정상일 수 있다.** 사람이 조직을 옮기면 과거 분석의 `org_id` 는 그대로
두는 것이 맞다. 검사 결과를 보고 판단한다.

---

## 8. PostgreSQL 이식

현재 스키마 주석이 「PostgreSQL 이식 전제」라고 적고 있다. 새로 쓰는 것도 맞춘다.

| SQLite | PostgreSQL | 비고 |
|---|---|---|
| `INTEGER PRIMARY KEY AUTOINCREMENT` | `BIGSERIAL PRIMARY KEY` | |
| `TEXT` 날짜 (ISO 문자열) | `TIMESTAMPTZ` | 현재 관례를 유지. 이식 때 일괄 변환 |
| `date('now')` | `CURRENT_DATE` | **질의에 박지 말고** 애플리케이션에서 넘긴다 |
| `INTEGER` 불리언 | `BOOLEAN` | `active` · `withheld` |
| `CHECK (kind IN …)` | 그대로 | 또는 `ENUM` |

`date('now')` 를 SQL 에 쓰면 이식할 때 전부 찾아야 한다. **5절 계약 검사도
오늘 날짜를 인자로 받게** 쓴다.

---

## 9. 되돌리기

8단계 중 어디서 멈추든 **기존 코드가 계속 돌아야 한다.** 그래서 이 순서로 짰다.

- 1~6단계는 **추가만** 한다. 기존 컬럼·값을 지우지 않는다
- 5단계(역할 변환)만 기존 값을 바꾼다 → 역변환 질의를 함께 준비한다
- 8단계(코드 전환) 전까지 기존 코드가 `users.credits` 로 정상 동작한다

```sql
-- 5단계 역변환
UPDATE users SET role = 'user'  WHERE role IN ('individual','org_admin','org_member');
UPDATE users SET role = 'admin' WHERE role = 'staff';
```

조직 소속까지 만든 뒤 되돌리면 `org_admin` 과 `org_member` 가 모두 `user` 가
되어 **구분이 사라진다.** 역변환은 5단계 직후에만 안전하다. 그 뒤로는 백업에서
복구한다 — 마이그레이션 전에 `data/app.db` 를 복사해 둔다.

---

## 10. 다음 단계

| 순서 | 할 일 | 선행 |
|---|---|---|
| 1 | 이 설계 확정 | |
| 2 | 마이그레이션 스크립트 + 정합성 검사 | 1 |
| 3 | `spend()` 로 차감 통일 · 1.1 결함 제거 | 2 |
| 4 | 권한 범위 질의 적용 (6절) | 2 |
| 5 | 신설 API 15개 | 3·4 |
| 6 | 신설 화면 8개 | 5 |

3번을 2번과 함께 해야 한다. 계정은 만들었는데 차감이 옛 경로로 돌면 잔액이
두 곳에서 갈린다.
