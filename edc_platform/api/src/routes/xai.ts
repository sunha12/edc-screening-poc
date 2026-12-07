/** 전역 XAI · XAI 설계의 **Level 1 (Technical XAI)**.
 *
 * 왜 바꿨나
 *   여기에 원래 「진단 데이터」가 있었다 — 적용범위 × 등급, 확률 히스토그램,
 *   보류 사유. 전부 **우리 서비스 사용 통계**였다. 판정 10건을 모아 놓고
 *   모델에 대해 말할 수 있는 것이 없고, 정답 라벨도 없어 성능 이야기도
 *   못 했다. 설계가 Level 1 에서 요구하는 것은 **Global·Local SHAP 과
 *   중요 descriptor·fingerprint** 다. 그쪽으로 옮겼다.
 *
 * 숫자의 출처
 *   학습셋 Train 5,631 건에 TreeSHAP 을 돌린 결과다. **Test 를 읽지 않았다.**
 *   모델 서비스가 `global_xai.json` 을 읽어 그대로 준다. API 는 열람 범위만
 *   본다 — 숫자를 다시 만들지 않는다.
 *
 * 열람 범위
 *   분석가·컨설턴트·관리자. 고객에게는 Level 3 으로 정제해 준다 (판정 결과
 *   화면의 구조 신호). 전역 SHAP 표를 그대로 보여 주지 않는다.
 */
import type { FastifyInstance } from "fastify";
import { ModelError, model } from "../model.js";
import { requireUser } from "../auth.js";

export default async function xaiRoutes(app: FastifyInstance) {
  app.get("/xai/global", async (req, reply) => {
    const u = await requireUser(req, reply);
    if (!u) return;
    if (u.tier === "customer" && u.role !== "admin") {
      return reply.code(403).send({ error: "전역 XAI 는 분석가·컨설턴트 화면입니다." });
    }
    try {
      return reply.send(await model.xaiGlobal());
    } catch (e) {
      if (e instanceof ModelError) {
        return reply.code(e.status === 422 ? 422 : 502).send({ error: e.message });
      }
      throw e;
    }
  });

  /** 규제 대조 · **분석가 전용.**
   *
   * ECHA 가 결론을 낸 물질에서 우리 모델이 반대로 답한 건을 찾는다.
   * 모델 개선이 역할인 사람에게 「무엇을 틀렸나」가 일거리다.
   *
   * 컨설턴트·고객에게 열지 않는 이유 · 이 화면이 말하는 것은 **모델의
   * 약점**이다. 고객 설명용 근거가 아니고, 컨설턴트의 검토 절차에도
   * 들어오지 않는다.
   */
  app.get("/regulatory", async (req, reply) => {
    const u = await requireUser(req, reply);
    if (!u) return;
    if (u.tier !== "analyst" && u.role !== "admin") {
      return reply.code(403).send({ error: "규제 대조는 분석가 화면입니다." });
    }
    try {
      return reply.send(await model.regulatory());
    } catch (e) {
      if (e instanceof ModelError) {
        return reply.code(e.status === 422 ? 422 : 502).send({ error: e.message });
      }
      throw e;
    }
  });

  /** 모델 진단 · **분석가 전용.**
   *
   * 학습셋에 대한 out-of-fold 예측에서 혼동행렬 네 칸을 가른다.
   * 규제 대조가 **외부 기준**으로 본 오류라면, 이쪽은 **학습 라벨
   * 기준**으로 본 오류다. 모델을 고치는 사람은 둘 다 본다.
   */
  const analystOnly = async (req: Parameters<typeof requireUser>[0],
                             reply: Parameters<typeof requireUser>[1]) => {
    const u = await requireUser(req, reply);
    if (!u) return null;
    if (u.tier !== "analyst" && u.role !== "admin") {
      reply.code(403).send({ error: "모델 진단은 분석가 화면입니다." });
      return null;
    }
    return u;
  };

  app.get("/errors", async (req, reply) => {
    if (!(await analystOnly(req, reply))) return;
    const q = req.query as Record<string, string | undefined>;
    const qs = new URLSearchParams();
    for (const k of ["cell", "sort", "limit", "offset", "q"]) {
      if (q[k]) qs.set(k, String(q[k]));
    }
    try {
      return reply.send(await model.errors(qs.toString()));
    } catch (e) {
      if (e instanceof ModelError) {
        return reply.code(e.status ?? 502).send({ error: e.message });
      }
      throw e;
    }
  });

  /** MACCS 비트 하나의 구조 · **분석가 전용은 아니다.**
   *
   *  이 비트를 띄우는 판정 근거 표는 지금 컨설턴트·분석가 화면에만
   *  있지만, 여는 조건을 층위로 묶지는 않는다. 비트의 구조식은 공개된
   *  정의이고 입력 물질은 요청자가 이미 가진 것이라, 가려서 얻는 것이
   *  없다. 로그인만 확인한다. */
  app.get("/maccs-bit", async (req, reply) => {
    const u = await requireUser(req, reply);
    if (!u) return;
    const q = req.query as Record<string, string | undefined>;
    const bit = Number(q.bit);
    if (!Number.isInteger(bit) || bit < 0 || bit > 166) {
      return reply.code(400).send({ error: "비트 번호를 확인하십시오." });
    }
    try {
      return reply.send(await model.maccsBit(bit, q.smiles ?? ""));
    } catch (e) {
      if (e instanceof ModelError) {
        return reply.code(e.status ?? 502).send({ error: e.message });
      }
      throw e;
    }
  });

  app.get("/error-detail", async (req, reply) => {
    if (!(await analystOnly(req, reply))) return;
    const q = req.query as Record<string, string | undefined>;
    const qs = new URLSearchParams();
    // 학습셋 안이면 번호로, 밖이면 구조로 찾는다.
    if (q.molId) qs.set("mol_id", q.molId);
    if (q.smiles) qs.set("smiles", q.smiles);
    // 분석 원인 화면은 판정 결과 전체를 함께 받는다.
    if (q.full) qs.set("full", "1");
    try {
      return reply.send(await model.errorDetail(qs.toString()));
    } catch (e) {
      if (e instanceof ModelError) {
        return reply.code(e.status ?? 502).send({ error: e.message });
      }
      throw e;
    }
  });
}
