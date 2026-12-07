/** EDC Screening API 서버
 *
 * 책임 · 인증 · 회원 · 크레딧 · 분석 내역 · 모델 서비스 프록시
 * 화학 처리와 추론은 하지 않는다. model 서비스(Python)가 담당한다.
 *
 * 실행 · npm run dev
 */
import Fastify from "fastify";
import cookie from "@fastify/cookie";
import cors from "@fastify/cors";
import { config } from "./config.js";
import { db } from "./db/index.js";
import { ModelError, model } from "./model.js";
import authRoutes from "./routes/auth.js";
import assessRoutes from "./routes/assess.js";
import analysesRoutes from "./routes/analyses.js";
import queueRoutes from "./routes/queue.js";
import xaiRoutes from "./routes/xai.js";
import adminRoutes from "./routes/admin.js";
import externalRoutes from "./routes/external.js";

const app = Fastify({
  logger: { level: config.isProd ? "info" : "warn" },
  // 문의 첨부 이미지를 base64로 받는다. 3장 × 2MB에 인코딩 증가분을 더한 값.
  bodyLimit: 12 * 1024 * 1024,
});

await app.register(cors, {
  origin: config.webOrigin,
  credentials: true,   // 쿠키 세션을 쓰므로 필수
});
await app.register(cookie);

app.get("/health", async () => {
  const users = (db.prepare("SELECT COUNT(*) n FROM users").get() as { n: number }).n;
  const analyses = (db.prepare("SELECT COUNT(*) n FROM analyses").get() as { n: number }).n;
  let modelHealth: unknown = null;
  let modelUp = false;
  try {
    modelHealth = await model.health();
    modelUp = true;
  } catch (e) {
    modelHealth = { error: (e as ModelError).message };
  }
  return {
    status: modelUp ? "ok" : "degraded",
    api: { users, analyses, dbPath: config.dbPath },
    model: modelHealth,
  };
});

await app.register(authRoutes);
await app.register(assessRoutes);
await app.register(analysesRoutes);
await app.register(queueRoutes);
await app.register(xaiRoutes);
await app.register(adminRoutes);
await app.register(externalRoutes);

app.setNotFoundHandler((req, reply) => {
  reply.code(404).send({ error: `경로를 찾을 수 없습니다 · ${req.method} ${req.url}` });
});

app.setErrorHandler((err, _req, reply) => {
  app.log.error(err);
  const e = err as { statusCode?: number; message?: string };
  const status = e.statusCode ?? 500;
  // 5xx는 내부 메시지를 밖으로 내보내지 않는다
  reply.code(status).send({
    error: status >= 500 ? "서버 오류가 발생했습니다." : (e.message ?? "요청을 처리할 수 없습니다."),
  });
});

try {
  await app.listen({ port: config.port, host: "127.0.0.1" });
  console.log(`[api] http://127.0.0.1:${config.port}`);
  console.log(`[api] model  → ${config.modelUrl}`);
  console.log(`[api] web    → ${config.webOrigin}`);
  if (config.jwtSecret.startsWith("dev-only")) {
    console.warn("[api] 경고 · 개발용 JWT_SECRET을 쓰고 있습니다. 운영에서는 교체하십시오.");
  }
} catch (e) {
  console.error(e);
  process.exit(1);
}
