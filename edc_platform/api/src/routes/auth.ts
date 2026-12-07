/** 인증 라우트 · 회원가입 · 로그인 · 로그아웃 · 내 정보 */
import type { FastifyInstance } from "fastify";
import { z } from "zod";
import { config } from "../config.js";
import { db, now } from "../db/index.js";
import {
  clearSession, currentUser, hashPassword, isBillable, issueSession,
  passwordProblem, requireUser, verifyPassword,
} from "../auth.js";

const signupBody = z.object({
  email: z.string().email("이메일 형식이 올바르지 않습니다."),
  name: z.string().min(1, "이름을 입력하십시오.").max(60),
  password: z.string().min(1),
  org: z.string().max(120).optional(),
  agree: z.boolean().refine((v) => v, "이용 조건에 동의해야 가입할 수 있습니다."),
});

const loginBody = z.object({
  email: z.string().min(1),
  password: z.string().min(1),
});

const passwordBody = z.object({
  current: z.string().min(1),
  next: z.string().min(1),
});

type UserRow = {
  id: number; email: string; name: string; org: string | null;
  credits: number; created_at: string; role: "user" | "admin";
  tier: "analyst" | "consultant" | "customer";
  pw_salt: string; pw_hash: string;
};

export default async function authRoutes(app: FastifyInstance) {
  app.post("/auth/signup", async (req, reply) => {
    const parsed = signupBody.safeParse(req.body);
    if (!parsed.success) {
      const msg = parsed.error.issues[0]?.message ?? "입력을 확인하십시오.";
      return reply.code(400).send({ error: msg });
    }
    const { email, name, password, org } = parsed.data;
    const problem = passwordProblem(password);
    if (problem) return reply.code(400).send({ error: problem });

    const lower = email.trim().toLowerCase();
    const dup = db.prepare("SELECT 1 FROM users WHERE email = ?").get(lower);
    if (dup) return reply.code(409).send({ error: "이미 가입된 이메일입니다." });

    const { salt, hash } = hashPassword(password);
    const ts = now();
    const info = db
      .prepare(
        "INSERT INTO users (email,name,org,pw_salt,pw_hash,credits,created_at) " +
        "VALUES (?,?,?,?,?,?,?)",
      )
      .run(lower, name.trim(), org?.trim() || null, salt, hash,
           config.signupCredits, ts);
    const uid = Number(info.lastInsertRowid);
    db.prepare(
      "INSERT INTO credit_ledger (user_id,created_at,delta,reason) VALUES (?,?,?,?)",
    ).run(uid, ts, config.signupCredits, "가입 지급");

    await issueSession(reply, uid);
    return reply.send({
      user: {
        id: uid, email: lower, name: name.trim(), org: org?.trim() || null,
        credits: config.signupCredits, created_at: ts, role: "user",
        tier: "customer" as const,
      },
    });
  });

  app.post("/auth/login", async (req, reply) => {
    const parsed = loginBody.safeParse(req.body);
    if (!parsed.success) return reply.code(400).send({ error: "입력을 확인하십시오." });
    const { email, password } = parsed.data;

    const row = db
      .prepare("SELECT * FROM users WHERE email = ?")
      .get(email.trim().toLowerCase()) as UserRow | undefined;

    // 이메일 존재 여부를 구분해 알리지 않는다. 계정 열거를 막기 위한 것이다.
    if (!row || !verifyPassword(password, row.pw_salt, row.pw_hash)) {
      return reply.code(401).send({ error: "이메일 또는 비밀번호가 올바르지 않습니다." });
    }
    await issueSession(reply, row.id);
    return reply.send({
      user: {
        id: row.id, email: row.email, name: row.name, org: row.org,
        credits: row.credits, created_at: row.created_at, role: row.role,
        tier: row.tier, billable: isBillable(row),
      },
    });
  });

  /** 관리자 로그인 · 관리자가 아니면 세션을 아예 만들지 않는다.
   *
   * 일반 로그인으로 들여보낸 뒤 화면에서 role을 보고 되돌리면, 실패한
   * 시도에도 세션이 한 번 열린다. 관리자 콘솔 입구에서는 그 순간을 두지
   * 않는다. 비밀번호가 틀린 경우와 권한이 없는 경우도 구분해 알린다.
   */
  app.post("/auth/admin-login", async (req, reply) => {
    const parsed = loginBody.safeParse(req.body);
    if (!parsed.success) return reply.code(400).send({ error: "입력을 확인하십시오." });
    const { email, password } = parsed.data;

    const row = db
      .prepare("SELECT * FROM users WHERE email = ?")
      .get(email.trim().toLowerCase()) as UserRow | undefined;

    if (!row || !verifyPassword(password, row.pw_salt, row.pw_hash)) {
      return reply.code(401).send({ error: "이메일 또는 비밀번호가 올바르지 않습니다." });
    }
    if (row.role !== "admin") {
      return reply.code(403).send({
        error: "관리자 계정이 아닙니다. 권한이 필요하면 담당자에게 문의하십시오.",
      });
    }
    await issueSession(reply, row.id);
    return reply.send({
      user: {
        id: row.id, email: row.email, name: row.name, org: row.org,
        credits: row.credits, created_at: row.created_at, role: row.role,
        tier: row.tier, billable: isBillable(row),
      },
    });
  });

  app.post("/auth/logout", async (_req, reply) => {
    clearSession(reply);
    return reply.send({ ok: true });
  });

  /** 비밀번호 변경 · 현재 비밀번호를 다시 확인한다.
   *
   * 세션 쿠키만으로 바꿀 수 있게 두면, 자리를 비운 사이 브라우저를 만진
   * 사람이 계정을 가져갈 수 있다.
   */
  app.post("/auth/password", async (req, reply) => {
    const u = await requireUser(req, reply);
    if (!u) return;
    const parsed = passwordBody.safeParse(req.body);
    if (!parsed.success) return reply.code(400).send({ error: "입력을 확인하십시오." });
    const { current, next } = parsed.data;

    const row = db.prepare("SELECT * FROM users WHERE id = ?").get(u.id) as
      UserRow | undefined;
    if (!row) return reply.code(404).send({ error: "계정을 찾을 수 없습니다." });
    if (!verifyPassword(current, row.pw_salt, row.pw_hash)) {
      return reply.code(401).send({ error: "현재 비밀번호가 올바르지 않습니다." });
    }
    if (verifyPassword(next, row.pw_salt, row.pw_hash)) {
      return reply.code(400).send({ error: "지금 쓰고 있는 비밀번호와 같습니다." });
    }
    const problem = passwordProblem(next);
    if (problem) return reply.code(400).send({ error: problem });

    const { salt, hash } = hashPassword(next);
    db.prepare("UPDATE users SET pw_salt = ?, pw_hash = ? WHERE id = ?")
      .run(salt, hash, u.id);
    // 세션을 새로 발급한다. 비밀번호를 바꾼 시점 기준으로 유효기간도 다시 센다.
    await issueSession(reply, u.id);
    return reply.send({ ok: true });
  });

  app.get("/me", async (req, reply) => {
    const u = await currentUser(req);
    if (!u) return reply.code(401).send({ error: "로그인이 필요합니다." });
    // `billable` 을 서버가 실어 보낸다. 화면이 tier·role 로 같은 규칙을 다시
    // 쓰면 한쪽만 바뀌는 날이 온다 — 규칙은 `auth.ts` 하나뿐이어야 한다.
    return reply.send({ user: { ...u, billable: isBillable(u) } });
  });
}
