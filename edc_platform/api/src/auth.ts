/** 인증 · 비밀번호 해시와 JWT 쿠키 세션
 *
 * 비밀번호는 scrypt로 해시한다. Node 내장 crypto만 쓰므로 의존성이 없다.
 * 세션은 서명된 JWT를 httpOnly 쿠키로 내린다. localStorage에 토큰을 두지
 * 않는 이유는 XSS로 탈취되는 경로를 없애기 위한 것이다.
 */
import crypto from "node:crypto";
import { SignJWT, jwtVerify } from "jose";
// 타입 보강용 · setCookie/clearCookie/cookies 선언을 FastifyReply에 붙인다
import "@fastify/cookie";
import type { FastifyReply, FastifyRequest } from "fastify";
import { config } from "./config.js";
import { db } from "./db/index.js";

const KEY = new TextEncoder().encode(config.jwtSecret);
export const COOKIE = "edc_session";

const SCRYPT = { N: 16384, r: 8, p: 1, keylen: 64 };

export function hashPassword(password: string, salt?: string) {
  const s = salt ?? crypto.randomBytes(16).toString("hex");
  const h = crypto
    .scryptSync(password, Buffer.from(s, "hex"), SCRYPT.keylen, {
      N: SCRYPT.N, r: SCRYPT.r, p: SCRYPT.p,
    })
    .toString("hex");
  return { salt: s, hash: h };
}

export function verifyPassword(password: string, salt: string, expected: string) {
  const { hash } = hashPassword(password, salt);
  const a = Buffer.from(hash, "hex");
  const b = Buffer.from(expected, "hex");
  return a.length === b.length && crypto.timingSafeEqual(a, b);
}

/** 비밀번호 요건. 통과하면 null. */
export function passwordProblem(pw: string): string | null {
  if (pw.length < 10) return "비밀번호는 10자 이상이어야 합니다.";
  const kinds = [/[a-z]/, /[A-Z]/, /[0-9]/, /[^A-Za-z0-9]/].filter((r) => r.test(pw)).length;
  if (kinds < 3) return "영문 대문자·소문자·숫자·기호 중 3종류 이상을 포함해야 합니다.";
  return null;
}

export async function issueSession(reply: FastifyReply, userId: number) {
  const token = await new SignJWT({ uid: userId })
    .setProtectedHeader({ alg: "HS256" })
    .setIssuedAt()
    .setExpirationTime(`${config.sessionDays}d`)
    .sign(KEY);
  reply.setCookie(COOKIE, token, {
    httpOnly: true,
    sameSite: "lax",
    secure: config.secureCookie,
    path: "/",
    maxAge: config.sessionDays * 24 * 60 * 60,
  });
}

export function clearSession(reply: FastifyReply) {
  reply.clearCookie(COOKIE, { path: "/" });
}

export type User = {
  id: number; email: string; name: string; org: string | null;
  credits: number; created_at: string; role: "user" | "admin";
  tier: "analyst" | "consultant" | "customer";
};

/** 크레딧을 세는 상대인가.
 *
 * **고객만 센다.** 분석가는 모델을 만드는 쪽이고, 컨설턴트는 고객에게
 * 보고서를 만들어 주는 쪽이고, 관리자는 운영하는 쪽이다 — 셋 다 돈을 내고
 * 쓰는 사람이 아니다. 내부 사용량을 과금으로 묶으면 시연 중에 분석가가
 * 크레딧이 떨어져 모델을 못 돌리는 일이 생긴다.
 *
 * 한 곳에 두는 이유 · 과금 판단이 라우트마다 흩어지면 한쪽만 고치고 다른
 * 쪽을 잊는다. 화면 쪽도 같은 규칙을 봐야 하므로 `/auth/me` 가 이 값을
 * 그대로 실어 보낸다.
 */
export function isBillable(u: User): boolean {
  // 크레딧 기능 보류 · 되살릴 때 아래 한 줄을 다시 쓴다.
  // return u.tier === "customer" && u.role !== "admin";
  return false;
}

export async function currentUser(req: FastifyRequest): Promise<User | null> {
  const token = req.cookies[COOKIE];
  if (!token) return null;
  try {
    const { payload } = await jwtVerify(token, KEY);
    const uid = Number(payload.uid);
    if (!uid) return null;
    const row = db
      .prepare("SELECT id,email,name,org,credits,created_at,role,tier FROM users WHERE id = ?")
      .get(uid) as User | undefined;
    return row ?? null;
  } catch {
    return null;
  }
}

/** 관리자 전용 가드.
 *
 * 로그인하지 않았으면 401, 로그인했지만 관리자가 아니면 403을 준다. 둘을
 * 구분해야 화면이 "로그인하십시오"와 "권한이 없습니다"를 맞게 띄운다.
 */
export async function requireAdmin(req: FastifyRequest, reply: FastifyReply) {
  const u = await currentUser(req);
  if (!u) {
    reply.code(401).send({ error: "로그인이 필요합니다." });
    return null;
  }
  if (u.role !== "admin") {
    reply.code(403).send({ error: "관리자만 접근할 수 있습니다." });
    return null;
  }
  return u;
}

/** 로그인 필수 가드. 실패 시 401을 던진다. */
export async function requireUser(req: FastifyRequest, reply: FastifyReply) {
  const u = await currentUser(req);
  if (!u) {
    reply.code(401).send({ error: "로그인이 필요합니다." });
    return null;
  }
  return u;
}
