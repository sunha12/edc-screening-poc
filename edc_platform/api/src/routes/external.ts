/** 외부자료 연계 · EPA CompTox(CTX) · ECHA
 *
 * 무엇을 하는 라우트인가
 *   모델이 대조에 쓰는 **외부 자료를 들여오고 상태를 보는** 자리다.
 *   ECHA 는 공개 API 가 없어 사람이 엑셀로 받아 적어 올리고, EPA 는
 *   CTX API 키로 그때그때 조회한다. 판정을 다시 돌리지 않으므로
 *   크레딧을 차감하지 않는다.
 *
 * 열람 범위 · **분석가·컨설턴트.**
 *   올리면 ECHA 참조표가 통째로 바뀐다 — 모델 진단의 대조 기준과 판정
 *   결과의 「규제기관 평가」가 같이 바뀐다. 자기 물질의 결과를 보러 온
 *   고객이 들어올 자리가 아니다. 관리자는 운영하는 쪽이라 함께 연다.
 *
 * 올리는 방식 · base64 JSON 이다. multipart 를 쓰려면 플러그인과 다른
 *   전송 경로가 필요한데, 44행짜리 엑셀 한 장에 그만한 구조를 둘 이유가
 *   없다. 문의 첨부와 같은 방식이다.
 */
import type { FastifyInstance, FastifyReply, FastifyRequest } from "fastify";
import { z } from "zod";
import { requireUser } from "../auth.js";
import { ModelError, model } from "../model.js";

const keyBody = z.object({ key: z.string().min(8).max(200) });

/** 올린 파일 한 장. 양식은 44행 남짓이라 1MB 를 넘길 일이 없다.
 *  base64 는 원본보다 1/3 쯤 길어지므로 그만큼 여유를 둔다. */
const uploadBody = z.object({
  filename: z.string().min(1).max(260),
  dataBase64: z.string().min(1).max(8 * 1024 * 1024),
});

const restoreBody = z.object({ name: z.string().min(1).max(120) });

/** 분석가·컨설턴트 가드. `xai.ts` 의 `analystOnly` 와 같은 모양이다.
 *
 * 401 과 403 을 가른다 — 화면이 「로그인하십시오」와 「권한이
 * 없습니다」를 맞게 띄워야 한다.
 */
async function staffOnly(req: FastifyRequest, reply: FastifyReply) {
  const u = await requireUser(req, reply);
  if (!u) return null;
  if (u.tier !== "analyst" && u.tier !== "consultant" && u.role !== "admin") {
    reply.code(403).send({ error: "외부자료 연계는 분석가·컨설턴트 화면입니다." });
    return null;
  }
  return u;
}

/** 모델 오류를 그대로 내려 준다. 422 는 입력 문제라 사용자에게 보인다. */
function sendModelError(reply: FastifyReply, e: unknown): FastifyReply {
  if (e instanceof ModelError) {
    return reply.code(e.status ?? 502).send({ error: e.message });
  }
  throw e;
}

export default async function externalRoutes(app: FastifyInstance) {
  app.get("/external/status", async (req, reply) => {
    if (!(await staffOnly(req, reply))) return;
    try {
      return reply.send(await model.externalStatus());
    } catch (e) {
      return sendModelError(reply, e);
    }
  });

  /** API 키 교체 · 저장한 뒤 **실제 조회로** 점검한 결과를 함께 준다.
   *
   * 키 원문은 로그에도 응답에도 남기지 않는다. 모델 서비스가 가린
   * 모양만 상태에 실어 보낸다.
   */
  app.post("/external/ctx-key", async (req, reply) => {
    if (!(await staffOnly(req, reply))) return;
    const parsed = keyBody.safeParse(req.body);
    if (!parsed.success) {
      return reply.code(400).send({ error: "키를 확인하십시오." });
    }
    try {
      return reply.send(await model.externalCtxKey(parsed.data.key));
    } catch (e) {
      return sendModelError(reply, e);
    }
  });

  app.post("/external/ctx-test", async (req, reply) => {
    if (!(await staffOnly(req, reply))) return;
    try {
      return reply.send(await model.externalCtxTest());
    } catch (e) {
      return sendModelError(reply, e);
    }
  });

  /** 작성 양식 엑셀 · 파일 이름이 한글이라 **백분율 인코딩된 채로**
   *  내려간다. HTTP 헤더 값은 latin-1 로만 적을 수 있어 한글을 그대로
   *  실을 수 없다. 화면이 `decodeURIComponent` 로 되돌린다. */
  app.get("/external/echa-template", async (req, reply) => {
    if (!(await staffOnly(req, reply))) return;
    try {
      const out = await model.externalTemplate();
      return reply
        .type(out.contentType)
        .header("content-disposition",
                `attachment; filename*=UTF-8''${out.filename}`)
        .header("x-filename", out.filename)
        .send(out.data);
    } catch (e) {
      return sendModelError(reply, e);
    }
  });

  /** ECHA 자료 등록 · 올리면 **기존 표를 통째로 바꾼다.**
   *  확인은 화면에서 받는다. 바꾸기 전 백업은 모델 서비스가 남긴다. */
  app.post("/external/echa", async (req, reply) => {
    if (!(await staffOnly(req, reply))) return;
    const parsed = uploadBody.safeParse(req.body);
    if (!parsed.success) {
      return reply.code(400).send({ error: "올린 파일을 확인하십시오." });
    }
    try {
      return reply.send(await model.externalEcha(parsed.data));
    } catch (e) {
      return sendModelError(reply, e);
    }
  });

  app.post("/external/echa-restore", async (req, reply) => {
    if (!(await staffOnly(req, reply))) return;
    const parsed = restoreBody.safeParse(req.body);
    if (!parsed.success) {
      return reply.code(400).send({ error: "백업 이름을 확인하십시오." });
    }
    try {
      return reply.send(await model.externalEchaRestore(parsed.data.name));
    } catch (e) {
      return sendModelError(reply, e);
    }
  });
}
