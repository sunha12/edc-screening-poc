/** 시연 계정 생성
 *
 * 평가·시연용이다. 운영에서는 실행하지 않는다.
 *
 * 비밀번호는 소스에 두지 않고 환경변수로 받는다.
 *   SEED_PASSWORD        시연 계정 3층과 demo@ 계정의 공통 비밀번호
 *   SEED_ADMIN_PASSWORD  관리자 계정 비밀번호
 *
 * 실행 · SEED_PASSWORD=... SEED_ADMIN_PASSWORD=... npm run seed
 * (Windows PowerShell 은 `$env:SEED_PASSWORD="..."` 로 먼저 넣는다)
 */
import { config } from "../config.js";
import { db, now } from "./index.js";
import { hashPassword } from "../auth.js";

const EMAIL = "demo@chemtopia.test";
const PASSWORD = process.env.SEED_PASSWORD ?? "";
const ADMIN_PASSWORD = process.env.SEED_ADMIN_PASSWORD ?? "";
if (!PASSWORD || !ADMIN_PASSWORD) {
  console.error(
    "SEED_PASSWORD 와 SEED_ADMIN_PASSWORD 를 환경변수로 넣어 주십시오. " +
    "8자 이상으로 직접 정하는 값입니다.",
  );
  process.exit(1);
}
const CREDITS = 65;

const existing = db.prepare("SELECT id, credits FROM users WHERE email = ?")
  .get(EMAIL) as { id: number; credits: number } | undefined;

if (existing) {
  if (existing.credits < 20) {
    db.prepare("UPDATE users SET credits = ? WHERE id = ?").run(CREDITS, existing.id);
    db.prepare(
      "INSERT INTO credit_ledger (user_id,created_at,delta,reason) VALUES (?,?,?,?)",
    ).run(existing.id, now(), CREDITS - existing.credits, "시연 계정 충전");
    console.log(`시연 계정 크레딧 보충 → ${CREDITS}건`);
  } else {
    console.log(`시연 계정이 이미 있습니다 · 크레딧 ${existing.credits}건`);
  }
} else {
  const { salt, hash } = hashPassword(PASSWORD);
  const ts = now();
  const info = db
    .prepare(
      "INSERT INTO users (email,name,org,pw_salt,pw_hash,credits,created_at) " +
      "VALUES (?,?,?,?,?,?,?)",
    )
    .run(EMAIL, "시연 계정", "(주) 켐토피아", salt, hash, CREDITS, ts);
  db.prepare(
    "INSERT INTO credit_ledger (user_id,created_at,delta,reason) VALUES (?,?,?,?)",
  ).run(Number(info.lastInsertRowid), ts, CREDITS, "시연 계정 지급");
  console.log("시연 계정 생성 완료");
}

console.log(`  이메일   ${EMAIL}`);
console.log(`  가입 지급 크레딧 기본값 ${config.signupCredits}건`);

/* ---------------------------------------------------------------- 관리자 */
const ADMIN_EMAIL = "admin@chemtopia.test";

const admin = db.prepare("SELECT id, role FROM users WHERE email = ?")
  .get(ADMIN_EMAIL) as { id: number; role: string } | undefined;

if (admin) {
  if (admin.role !== "admin") {
    db.prepare("UPDATE users SET role = 'admin' WHERE id = ?").run(admin.id);
    console.log("");
    console.log("관리자 권한 복구 완료");
  } else {
    console.log("");
    console.log("관리자 계정이 이미 있습니다");
  }
} else {
  const a = hashPassword(ADMIN_PASSWORD);
  db.prepare(
    "INSERT INTO users (email,name,org,pw_salt,pw_hash,credits,created_at,role) " +
    "VALUES (?,?,?,?,?,?,?,'admin')",
  ).run(ADMIN_EMAIL, "관리자", "(주) 켐토피아", a.salt, a.hash, 0, now());
  console.log("");
  console.log("관리자 계정 생성 완료");
}
console.log(`  이메일   ${ADMIN_EMAIL}`);

/* ------------------------------------------------- 시연 계정 3층 (tier) */
/** 분석 깊이 3층을 한 번에 보여주기 위한 계정.
 *
 * tier 는 role 과 축이 다르다 — role 은 관리자 권한, tier 는 **같은 분석
 * 결과를 어디까지 펼쳐 보이는가**다. 셋 다 일반 사용자(role='user')이며,
 * 같은 물질을 넣었을 때 화면이 어떻게 달라지는지 비교하는 용도다.
 *
 * 비밀번호가 소스에 있으므로 운영에서는 실행하지 않는다.
 */
const TIERS: Array<{
  email: string; name: string; org: string;
  tier: "analyst" | "consultant" | "customer"; credits: number; note: string;
}> = [
  { email: "analyst@chemtopia.test", name: "시연 · 분석가",
    org: "(주) 켐토피아", tier: "analyst", credits: 200,
    note: "모델 내부 · Feature · SHAP · 원시 진단" },
  { email: "consultant@chemtopia.test", name: "시연 · 컨설턴트",
    org: "(주) 켐토피아", tier: "consultant", credits: 200,
    note: "검토 대기함 · 물질별 근거 · 보고서 작성" },
  { email: "customer@chemtopia.test", name: "시연 · 고객",
    org: "고객사", tier: "customer", credits: 65,
    note: "결과 요약 · 쉬운 설명 · 다음 조치" },
];
const TIER_PASSWORD = PASSWORD;

console.log("");
console.log("시연 계정 3층");
for (const t of TIERS) {
  const row = db.prepare("SELECT id, tier, credits FROM users WHERE email = ?")
    .get(t.email) as { id: number; tier: string; credits: number } | undefined;

  if (row) {
    // 이미 있으면 tier 와 크레딧만 맞춘다 — 비밀번호는 덮어쓰지 않는다
    if (row.tier !== t.tier || row.credits < 20) {
      db.prepare("UPDATE users SET tier = ?, credits = ? WHERE id = ?")
        .run(t.tier, Math.max(row.credits, t.credits), row.id);
      console.log(`  보정 · ${t.email}`);
    }
  } else {
    const { salt, hash } = hashPassword(TIER_PASSWORD);
    const ts = now();
    const info = db.prepare(
      "INSERT INTO users (email,name,org,pw_salt,pw_hash,credits,created_at,role,tier) " +
      "VALUES (?,?,?,?,?,?,?,'user',?)",
    ).run(t.email, t.name, t.org, salt, hash, t.credits, ts, t.tier);
    db.prepare(
      "INSERT INTO credit_ledger (user_id,created_at,delta,reason) VALUES (?,?,?,?)",
    ).run(Number(info.lastInsertRowid), ts, t.credits, "시연 계정 지급");
    console.log(`  생성 · ${t.email}`);
  }
  console.log(`         ${t.tier.padEnd(10)} ${t.note}`);
}
