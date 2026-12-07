/** 판정 라우트
 *
 * 크레딧을 먼저 차감하고 모델을 호출한다. 실패하면 되돌린다. 선차감은
 * 동시 요청이 잔여 한도를 넘기는 것을 막기 위한 것이다.
 *
 * 모델 서비스는 외부에 열지 않으므로 이 경로가 유일한 추론 진입점이다.
 */
import type { FastifyInstance } from "fastify";
import { z } from "zod";
import { config } from "../config.js";
import { db, now } from "../db/index.js";
import { isBillable, requireUser } from "../auth.js";
import { ModelError, model, type Assessment } from "../model.js";

const baseBody = z.object({
  query: z.string().min(1).max(4000),
  inputType: z.enum(["smiles", "cas", "name", "molblock"]).default("smiles"),
  knownCas: z.string().max(40).nullish(),
  knownName: z.string().max(200).nullish(),
  lookup: z.boolean().default(true),
  forceWithheld: z.boolean().default(false),
});

const reportBody = baseBody.extend({
  kind: z.enum(["screening", "qprf", "qprf_endpoint"]).default("screening"),
  // kind="qprf_endpoint" 일 때 주인공이 되는 endpoint (NR-ER 등).
  endpoint: z.string().max(40).optional(),
  organization: z.string().max(120).optional(),
  address: z.string().max(240).optional(),
  person: z.string().max(60).nullish(),
  client: z.string().max(120).nullish(),
  date: z.string().max(40).nullish(),
  regulatoryPurpose: z.string().max(240).nullish(),
  conclusion: z.string().max(4000).nullish(),
  // 어느 판정으로 만든 보고서인가. 보고서 요청 내역에 산출을 기록한다.
  analysisId: z.number().int().positive().optional(),
});

/** 저장해 둔 보고서를 PDF 로 받는 요청.
 *  어느 판정의 어느 양식인지만 주면 된다 — HTML 은 DB 에 있다. */
const pdfBody = z.object({
  analysisId: z.number().int().positive(),
  // 'screening' · 'qprf' · 'qprf:NR-ER' 처럼 내역에 적힌 양식 이름.
  kinds: z.array(z.string().min(1).max(60)).min(1).max(20),
});

/** 원장 행 id를 돌려준다. 차감 시점에는 아직 분석 id가 없으므로
 *  저장이 끝난 뒤 이 id로 ref_id를 채운다. */
function addCredits(
  userId: number, delta: number, reason: string, refId?: number,
): number {
  db.prepare("UPDATE users SET credits = MAX(credits + ?, 0) WHERE id = ?")
    .run(delta, userId);
  const info = db.prepare(
    "INSERT INTO credit_ledger (user_id,created_at,delta,reason,ref_id) " +
    "VALUES (?,?,?,?,?)",
  ).run(userId, now(), delta, reason, refId ?? null);
  return Number(info.lastInsertRowid);
}

export default async function assessRoutes(app: FastifyInstance) {
  /** 구조 확인 · 크레딧을 쓰지 않는다. 판정 전에 물질을 확인하는 단계다. */
  app.post("/identify", async (req, reply) => {
    const u = await requireUser(req, reply);
    if (!u) return;
    const parsed = baseBody.safeParse(req.body);
    if (!parsed.success) return reply.code(400).send({ error: "입력을 확인하십시오." });
    const p = parsed.data;
    try {
      return reply.send(await model.identify({
        query: p.query, input_type: p.inputType, lookup: p.lookup,
        known_cas: p.knownCas ?? null, known_name: p.knownName ?? null,
      }));
    } catch (e) {
      const err = e as ModelError;
      return reply.code(err.status ?? 502).send({ error: err.message });
    }
  });

  app.post("/assess", async (req, reply) => {
    const u = await requireUser(req, reply);
    if (!u) return;
    const parsed = baseBody.safeParse(req.body);
    if (!parsed.success) return reply.code(400).send({ error: "입력을 확인하십시오." });
    const p = parsed.data;

    /** 켐토피아 내부 사용자는 과금하지 않는다.
     *
     * 컨설턴트는 **켐토피아 직원**이다 — 고객에게 요청받은 물질을 돌려
     * 보고서를 만들어 주는 사람이지, 돈을 내고 쓰는 고객이 아니다.
     * 분석가도 관리자도 같다. 크레딧은 **고객에게만** 센다 — 판단은
     * `auth.ts` 의 `isBillable` 한 곳에 있다.
     *
     * `cost = 0` 이면 아래 잔액 검사·차감·환불이 모두 0으로 지나간다.
     * 원장에는 0건 기록이 남아 "누가 몇 건 돌렸는지"는 그대로 보인다.
     */
    const cost = isBillable(u) ? config.creditPerAnalysis : 0;
    if (u.credits < cost) {
      return reply.code(402).send({
        error: `크레딧이 부족합니다. 현재 ${u.credits}건 · 필요 ${cost}건`,
        credits: u.credits,
      });
    }

    const ledgerId = addCredits(u.id, -cost, "판정 차감");
    let a: Assessment;
    try {
      a = await model.assess({
        query: p.query, input_type: p.inputType, lookup: p.lookup,
        known_cas: p.knownCas ?? null, known_name: p.knownName ?? null,
        force_withheld: p.forceWithheld, with_charts: true,
      });
    } catch (e) {
      addCredits(u.id, cost, "판정 실패 환불");
      const err = e as ModelError;
      return reply.code(err.status ?? 502).send({ error: err.message });
    }

    // 내역에는 화면 재구성에 필요한 최소 정보만 남긴다. SVG는 저장하지 않는다.
    const payload = {
      smiles: a.identity.smiles,
      overallLabel: a.overallLabel,
      overallProbability: a.overallProbability,
      grade: a.grade,
      withheld: a.withheld,
      tLow: a.tLow,
      tHigh: a.tHigh,
      endpoints: a.endpoints.map((e) => ({
        endpoint: e.endpoint, shorthand: e.shorthand, label: e.label,
        probability: e.probability, isLbd: e.isLbd,
      })),
      ad: {
        within: a.ad.within, failed: a.ad.failedMethods,
        maxSimilarity: a.ad.maxSimilarity,
        similarityThreshold: a.ad.similarityThreshold,
        leverage: a.ad.leverage, leverageThreshold: a.ad.leverageThreshold,
        outOfRange: a.ad.outOfRange, reasons: a.ad.reasons,
      },
      riskFlag: [a.riskFlag.name, a.riskFlag.description],
      isDummy: a.isDummy,
    };

    const info = db
      .prepare(
        "INSERT INTO analyses " +
        "(user_id,created_at,input_value,input_type,smiles,inchikey,cas,name," +
        " grade,withheld,probability,ad_within,risk_flag,n_active_nr,payload,credits_used) " +
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
      )
      .run(
        u.id, now(), p.query.slice(0, 400), p.inputType, a.identity.smiles,
        a.identity.inchikey, a.identity.cas, a.identity.chemicalName,
        a.grade, a.withheld ? 1 : 0, a.overallProbability, a.ad.within ? 1 : 0,
        a.withheld ? null : a.riskFlag.name, a.nActiveNr,
        JSON.stringify(payload), cost,
      );

    // 차감 원장에 분석 id를 연결한다. 마이페이지 원장에서 결과로 이동한다.
    db.prepare("UPDATE credit_ledger SET ref_id = ? WHERE id = ?")
      .run(Number(info.lastInsertRowid), ledgerId);

    const credits = (db.prepare("SELECT credits FROM users WHERE id = ?")
      .get(u.id) as { credits: number }).credits;

    return reply.send({
      analysisId: Number(info.lastInsertRowid),
      credits,
      assessment: a,
    });
  });

  /** 보고서 · 재발급은 크레딧을 차감하지 않는다. */
  app.post("/report", async (req, reply) => {
    const u = await requireUser(req, reply);
    if (!u) return;
    const parsed = reportBody.safeParse(req.body);
    if (!parsed.success) return reply.code(400).send({ error: "입력을 확인하십시오." });
    const p = parsed.data;
    if (p.kind === "qprf_endpoint" && !p.endpoint) {
      return reply.code(400).send({ error: "endpoint 를 지정하십시오." });
    }
    // 내역에 남기는 양식 이름. endpoint 별 QPRF 는 서로 다른 문서이므로
    // `qprf:NR-ER` 처럼 endpoint 를 붙여 줄을 따로 둔다.
    const kindKey = p.kind === "qprf_endpoint" ? `qprf:${p.endpoint}` : p.kind;
    try {
      const out = await model.report({
        query: p.query, input_type: p.inputType, kind: p.kind,
        endpoint: p.endpoint ?? null,
        known_cas: p.knownCas ?? null, known_name: p.knownName ?? null,
        organization: p.organization ?? u.org ?? "(주) 켐토피아",
        address: p.address ?? "서울 구로구 디지털로 33길 48 대륭포스트타워 7차",
        person: p.person ?? u.name,
        client: p.client ?? null,
        date: p.date ?? null,
        regulatory_purpose: p.regulatoryPurpose ?? null,
        conclusion: p.conclusion ?? null,
      });

      // **산출을 기록한다.** 대기 중인 고객 요청이 있으면 그 줄을 채우고,
      // 없으면 컨설턴트가 직접 만든 건으로 한 줄 남긴다. 이렇게 해야
      // 「요청받아 만든 것」과 「직접 만든 것」이 목록에서 갈린다.
      if (p.analysisId) {
        // 채울 줄을 찾는다. 대기 중인 고객 요청이 먼저고, 없으면 같은
        // 판정에 대해 **같은 양식으로 이미 만든 줄**을 다시 쓴다. 재발급은
        // 새 일이 아니므로 줄을 늘리지 않는다 (양식이 다르면 다른 문서다).
        const pending = (db.prepare(
          "SELECT id FROM report_requests " +
          "WHERE analysis_id = ? AND generated_at IS NULL " +
          "ORDER BY id LIMIT 1",
        ).get(p.analysisId) as { id: number } | undefined)
          ?? (db.prepare(
            "SELECT id FROM report_requests " +
            "WHERE analysis_id = ? AND generated_kind = ? " +
            "ORDER BY id LIMIT 1",
          ).get(p.analysisId, kindKey) as { id: number } | undefined);
        // 만든 문서를 그대로 담아 둔다. 다시 볼 때 모델을 또 부르지 않는다.
        const fields = JSON.stringify({
          organization: p.organization ?? null, address: p.address ?? null,
          person: p.person ?? null, client: p.client ?? null, date: p.date ?? null,
          regulatoryPurpose: p.regulatoryPurpose ?? null,
          conclusion: p.conclusion ?? null,
        });
        if (pending) {
          db.prepare(
            "UPDATE report_requests SET generated_at = ?, generated_by = ?, " +
            "generator_name = ?, generated_kind = ?, html = ?, filename = ?, " +
            "fields = ? WHERE id = ?",
          ).run(now(), u.id, u.name, kindKey, out.html, out.filename, fields,
                pending.id);
        } else {
          db.prepare(
            "INSERT INTO report_requests " +
            "(analysis_id,created_at,origin,requested_by,requester_name," +
            " generated_at,generated_by,generator_name,generated_kind," +
            " html,filename,fields) " +
            "VALUES (?,?,'consultant',?,?,?,?,?,?,?,?,?)",
          ).run(p.analysisId, now(), u.id, u.name, now(), u.id, u.name, kindKey,
                out.html, out.filename, fields);
        }
      }
      return reply.send(out);
    } catch (e) {
      const err = e as ModelError;
      return reply.code(err.status ?? 502).send({ error: err.message });
    }
  });

  /** 보고서 PDF · 만들어 둔 문서를 서버에서 변환한다.
   *
   * HTML 로 내려 주면 고객에게 그대로 보낼 수 없다. 브라우저 인쇄는 한
   * 번에 한 장뿐이라, 여러 건을 받는 길이 없었다. 여기서는 양식 여러 개를
   * 한 번에 변환해 zip 으로 돌려준다.
   *
   * 모델을 다시 돌리지 않으므로 크레딧을 차감하지 않는다.
   */
  app.post("/report/pdf", async (req, reply) => {
    const u = await requireUser(req, reply);
    if (!u) return;
    const parsed = pdfBody.safeParse(req.body);
    if (!parsed.success) return reply.code(400).send({ error: "입력을 확인하십시오." });
    const { analysisId, kinds } = parsed.data;

    /** 소유 검사 · `/analyses/:id` 와 **같은 규칙**이다.
     *
     * 컨설턴트와 관리자는 고객 물질을 대신 검토하므로 전체를 열 수 있고,
     * 고객은 자기 판정만 본다.
     *
     * 전에는 이 검사가 `isBillable(u)` 에 걸려 있었다. 크레딧 기능을
     * 보류하면서 그 함수가 늘 false 를 돌려주게 되자 **소유 조건이 통째로
     * 빠져**, 로그인한 누구나 아무 판정의 보고서를 받을 수 있었다.
     * 과금과 권한은 같은 스위치에 묶어 둘 것이 아니다.
     */
    const wide = u.tier === "consultant" || u.role === "admin";
    const owns = db.prepare(
      "SELECT 1 FROM analyses WHERE id = ?" + (wide ? "" : " AND user_id = ?"),
    ).get(...(wide ? [analysisId] : [analysisId, u.id]));
    if (!owns) return reply.code(404).send({ error: "판정 기록을 찾을 수 없습니다." });

    const ph = kinds.map(() => "?").join(",");
    const rows = db.prepare(
      "SELECT generated_kind AS kind, filename, html FROM report_requests " +
      `WHERE analysis_id = ? AND generated_kind IN (${ph}) AND html IS NOT NULL ` +
      "ORDER BY id",
    ).all(analysisId, ...kinds) as { kind: string; filename: string; html: string }[];

    // 같은 양식을 여러 번 만들었으면 **마지막 것**만 보낸다.
    const latest = new Map<string, { filename: string; html: string }>();
    for (const r of rows) latest.set(r.kind, { filename: r.filename, html: r.html });
    const items = kinds
      .map((k) => latest.get(k))
      .filter((x): x is { filename: string; html: string } => !!x);
    if (!items.length) {
      return reply.code(404).send({ error: "먼저 보고서를 생성하십시오." });
    }

    try {
      const out = await model.pdf(items);
      return reply
        .type(out.contentType)
        .header("content-disposition",
                `attachment; filename="${out.filename}"`)
        .header("x-filename", out.filename)
        .send(out.data);
    } catch (e) {
      const err = e as ModelError;
      return reply.code(err.status ?? 502).send({ error: err.message });
    }
  });
}
