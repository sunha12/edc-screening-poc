/** 환경 설정. 운영에서는 JWT_SECRET을 반드시 교체한다. */
import path from "node:path";

const bool = (v: string | undefined, d: boolean) =>
  v === undefined ? d : /^(1|true|yes)$/i.test(v);

export const config = {
  port: Number(process.env.PORT ?? 4000),
  modelUrl: process.env.MODEL_URL ?? "http://127.0.0.1:8000",
  webOrigin: process.env.WEB_ORIGIN ?? "http://localhost:3000",
  dbPath: process.env.DB_PATH ?? path.join(process.cwd(), "data", "app.db"),
  jwtSecret: process.env.JWT_SECRET ?? "dev-only-change-me-0123456789abcdef",
  isProd: process.env.NODE_ENV === "production",
  secureCookie: bool(process.env.SECURE_COOKIE, process.env.NODE_ENV === "production"),
  sessionDays: Number(process.env.SESSION_DAYS ?? 7),
  signupCredits: Number(process.env.SIGNUP_CREDITS ?? 20),
  creditPerAnalysis: Number(process.env.CREDIT_PER_ANALYSIS ?? 1),
} as const;

if (config.isProd && config.jwtSecret.startsWith("dev-only")) {
  throw new Error("운영 환경에서 기본 JWT_SECRET을 사용할 수 없습니다.");
}
