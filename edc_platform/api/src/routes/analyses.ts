/** 분석 내역 · 크레딧 · 모델 정보 라우트 */
import type { FastifyInstance } from "fastify";
import { z } from "zod";
import { db, now } from "../db/index.js";
import { currentUser, requireUser } from "../auth.js";
import type { ActualLabel } from "../model.js";
import { ModelError, model } from "../model.js";

export type AnalysisRow = {
  id: number; created_at: string; input_value: string; input_type: string;
  smiles: string; inchikey: string | null; cas: string | null; name: string | null;
  grade: string | null; withheld: number; probability: number | null;
  ad_within: number | null; risk_flag: string | null; n_active_nr: number | null;
  payload: string; credits_used: number;
};

export const toJson = (r: AnalysisRow) => ({
  id: r.id,
  createdAt: r.created_at,
  inputValue: r.input_value,
  inputType: r.input_type,
  smiles: r.smiles,
  inchikey: r.inchikey,
  cas: r.cas,
  name: r.name,
  grade: r.grade,
  withheld: !!r.withheld,
  probability: r.probability,
  adWithin: !!r.ad_within,
  riskFlag: r.risk_flag,
  nActiveNr: r.n_active_nr,
  creditsUsed: r.credits_used,
  payload: JSON.parse(r.payload) as Record<string, unknown>,
});

/** 판정 한 건을 읽을 권한.
 *
 * 본인 것은 당연히 읽는다. 여기에 **컨설턴트와 관리자**를 더한다 —
 * 컨설턴트는 검토 대기함에서 남이 낸 물질을 열어 근거를 보는 사람이고,
 * 관리자는 문의 대응에 필요하다. 그 외에는 본인 것만 보인다.
 *
 * 삭제는 넓히지 않는다. 읽는 것과 지우는 것은 다른 일이다.
 */
function readable(
  id: number,
  u: { id: number; tier: string; role: string },
): AnalysisRow | undefined {
  const wide = u.tier === "consultant" || u.role === "admin";
  return db
    .prepare(
      wide
        ? "SELECT * FROM analyses WHERE id = ?"
        : "SELECT * FROM analyses WHERE id = ? AND user_id = ?",
    )
    .get(...(wide ? [id] : [id, u.id])) as AnalysisRow | undefined;
}

const listQuery = z.object({
  limit: z.coerce.number().int().min(1).max(500).default(50),
  grade: z.enum(["High", "Medium", "Low", "withheld"]).optional(),
  q: z.string().max(120).optional(),
});

/** 첨부 이미지 · 3장까지, 장당 2MB.
 *
 * mime은 허용 목록으로만 받고 내려줄 때 nosniff를 건다. 브라우저가 내용을
 * 보고 스크립트로 해석하는 일을 막기 위한 것이다.
 */
const MAX_FILES = 3;
const MAX_BYTES = 2 * 1024 * 1024;
const IMAGE_MIME = ["image/png", "image/jpeg", "image/webp", "image/gif"] as const;

const fileSchema = z.object({
  name: z.string().min(1).max(200),
  mime: z.enum(IMAGE_MIME),
  dataBase64: z.string().min(1),
});

const inquiryBody = z.object({
  kind: z.enum(["도입 문의", "기술 문의", "보고서 문의", "오류 신고", "기타"]),
  email: z.string().email("이메일 형식이 올바르지 않습니다."),
  name: z.string().min(1, "이름을 입력하십시오.").max(60),
  org: z.string().max(120).optional(),
  subject: z.string().min(1, "제목을 입력하십시오.").max(200),
  body: z.string().min(5, "내용을 조금 더 적어 주십시오.").max(4000),
  files: z.array(fileSchema).max(MAX_FILES, `이미지는 ${MAX_FILES}장까지 첨부할 수 있습니다.`)
    .optional(),
  // 판정 화면에서 보낸 검토 요청이면 그 판정 번호가 붙는다. 붙어 있을 때만
  // 보고서 요청으로도 한 줄 남긴다 — 일반 문의와 섞이지 않게 한다.
  analysisId: z.number().int().positive().optional(),
  requestNote: z.string().max(200).optional(),
});

export default async function analysesRoutes(app: FastifyInstance) {
  app.get("/analyses", async (req, reply) => {
    const u = await requireUser(req, reply);
    if (!u) return;
    const parsed = listQuery.safeParse(req.query);
    if (!parsed.success) return reply.code(400).send({ error: "조회 조건을 확인하십시오." });
    const { limit, grade, q } = parsed.data;

    let sql = "SELECT * FROM analyses WHERE user_id = ?";
    const args: Array<string | number> = [u.id];
    if (grade === "withheld") {
      sql += " AND withheld = 1";
    } else if (grade) {
      sql += " AND withheld = 0 AND grade = ?";
      args.push(grade);
    }
    if (q?.trim()) {
      sql += " AND (COALESCE(name,'') LIKE ? OR COALESCE(cas,'') LIKE ? OR smiles LIKE ?)";
      const like = `%${q.trim()}%`;
      args.push(like, like, like);
    }
    sql += " ORDER BY created_at DESC, id DESC LIMIT ?";
    args.push(limit);

    const rows = db.prepare(sql).all(...args) as AnalysisRow[];
    return reply.send({ items: rows.map(toJson) });
  });

  /** 구조 그림 하나 · 목록 카드가 쓴다.
   *
   * 목록(`/analyses`)에 SVG 를 싣지 않는 이유 · 한 건에 수 KB 라 200건이면
   * 목록이 수백 KB 가 된다. 그림이 필요한 몇 건만 여기로 따로 받아 간다.
   *
   * 임의의 SMILES 를 받지 않고 **이 사용자가 볼 수 있는 판정**의 id 로만
   * 받는다. 모델 서비스를 구조 변환기로 열어 두지 않기 위한 것이다.
   */
  app.get("/analyses/:id/structure", async (req, reply) => {
    const u = await requireUser(req, reply);
    if (!u) return;
    const row = readable(Number((req.params as { id: string }).id), u);
    if (!row) return reply.code(404).send({ error: "판정을 찾을 수 없습니다." });
    try {
      const { svg } = await model.structure(row.smiles, 300, 220);
      return reply.send({ svg });
    } catch (e) {
      if (e instanceof ModelError) return reply.code(502).send({ error: e.message });
      throw e;
    }
  });

  app.get("/analyses/summary", async (req, reply) => {
    const u = await requireUser(req, reply);
    if (!u) return;
    const s = db
      .prepare(
        "SELECT COUNT(*) n, COALESCE(SUM(credits_used),0) used, " +
        " SUM(CASE WHEN withheld=1 THEN 1 ELSE 0 END) held, " +
        " SUM(CASE WHEN withheld=0 AND grade='High' THEN 1 ELSE 0 END) high, " +
        " SUM(CASE WHEN withheld=0 AND grade='Medium' THEN 1 ELSE 0 END) medium, " +
        " SUM(CASE WHEN withheld=0 AND grade='Low' THEN 1 ELSE 0 END) low, " +
        " MIN(created_at) first, MAX(created_at) last " +
        "FROM analyses WHERE user_id = ?",
      )
      .get(u.id) as Record<string, number | string | null>;
    return reply.send({
      total: Number(s.n ?? 0),
      creditsUsed: Number(s.used ?? 0),
      withheld: Number(s.held ?? 0),
      high: Number(s.high ?? 0),
      medium: Number(s.medium ?? 0),
      low: Number(s.low ?? 0),
      first: s.first ?? null,
      last: s.last ?? null,
    });
  });

  app.get("/analyses/:id", async (req, reply) => {
    const u = await requireUser(req, reply);
    if (!u) return;
    const id = Number((req.params as { id: string }).id);
    if (!Number.isInteger(id)) return reply.code(400).send({ error: "잘못된 식별자입니다." });
    const row = readable(id, u);
    if (!row) return reply.code(404).send({ error: "기록을 찾을 수 없습니다." });
    return reply.send({ item: toJson(row) });
  });

  /** 지난 판정을 다시 계산해 돌려준다. 이미 과금된 건이므로 차감하지 않는다.
   *
   * 내역에는 SVG를 저장하지 않으므로(용량) 화면을 다시 그리려면 모델을
   * 한 번 더 호출해야 한다. 같은 SMILES에 같은 더미 로직이면 결과가
   * 동일하고, 실제 모델도 결정론적이므로 값이 달라지지 않는다.
   */
  app.get("/analyses/:id/assessment", async (req, reply) => {
    const u = await requireUser(req, reply);
    if (!u) return;
    const id = Number((req.params as { id: string }).id);
    const row = readable(id, u);
    if (!row) return reply.code(404).send({ error: "기록을 찾을 수 없습니다." });
    try {
      // 이름·CAS 가 비어 있는 기록이 있다. 판정 당시 PubChem 조회 결과를
      // 넘기지 않아 저장되지 못한 건들이다. 그대로 다시 그리면 화면에
      // No Information 만 남으므로, **없을 때만** 조회를 켜서 채운다.
      const needLookup = !row.cas && !row.name;
      const assessment = await model.assess({
        query: row.smiles, input_type: "smiles", lookup: needLookup,
        known_cas: row.cas, known_name: row.name,
        force_withheld: false, with_charts: true,
      });
      // 찾았으면 기록에도 적어 둔다 — 다음부터는 조회하지 않는다.
      if (needLookup && (assessment.identity.cas || assessment.identity.chemicalName)) {
        db.prepare("UPDATE analyses SET cas = ?, name = ? WHERE id = ?")
          .run(assessment.identity.cas, assessment.identity.chemicalName, id);
        row.cas = assessment.identity.cas;
        row.name = assessment.identity.chemicalName;
      }
      return reply.send({ item: toJson(row), assessment });
    } catch (e) {
      return reply.code((e as ModelError).status ?? 502)
        .send({ error: (e as Error).message });
    }
  });

  app.delete("/analyses/:id", async (req, reply) => {
    const u = await requireUser(req, reply);
    if (!u) return;
    const id = Number((req.params as { id: string }).id);
    const info = db
      .prepare("DELETE FROM analyses WHERE id = ? AND user_id = ?")
      .run(id, u.id);
    if (!info.changes) return reply.code(404).send({ error: "기록을 찾을 수 없습니다." });
    // 원장은 남긴다. 크레딧을 쓴 사실은 기록을 지워도 남아야 한다.
    // 다만 참조는 끊어 없는 결과로 이동하지 않게 한다.
    db.prepare("UPDATE credit_ledger SET ref_id = NULL WHERE user_id = ? AND ref_id = ?")
      .run(u.id, id);
    return reply.send({ ok: true });
  });

  /** 크레딧 충전 · 시연용이다. 실서비스에서는 결제 게이트웨이를 거쳐야 한다. */
  app.post("/credits/topup", async (req, reply) => {
    const u = await requireUser(req, reply);
    if (!u) return;
    const parsed = z.object({ amount: z.coerce.number().int().min(1).max(1000) })
      .safeParse(req.body);
    if (!parsed.success) return reply.code(400).send({ error: "충전 수량을 확인하십시오." });
    const n = parsed.data.amount;
    db.prepare("UPDATE users SET credits = credits + ? WHERE id = ?").run(n, u.id);
    db.prepare(
      "INSERT INTO credit_ledger (user_id,created_at,delta,reason) VALUES (?,?,?,?)",
    ).run(u.id, now(), n, "시연 충전");
    const credits = (db.prepare("SELECT credits FROM users WHERE id = ?")
      .get(u.id) as { credits: number }).credits;
    return reply.send({ credits });
  });

  app.get("/credits/ledger", async (req, reply) => {
    const u = await requireUser(req, reply);
    if (!u) return;
    const rows = db
      .prepare(
        "SELECT created_at, delta, reason, ref_id FROM credit_ledger " +
        "WHERE user_id = ? ORDER BY created_at DESC, id DESC LIMIT 100",
      )
      .all(u.id) as Array<{ created_at: string; delta: number; reason: string; ref_id: number | null }>;
    return reply.send({
      items: rows.map((r) => ({
        createdAt: r.created_at, delta: r.delta, reason: r.reason, refId: r.ref_id,
      })),
    });
  });

  /** 공개 정보 · 로그인 없이 볼 수 있다. 서비스 소개와 모델 정보 화면이 쓴다. */
  /** 문의 접수
   *
   * 메일 발송은 연동하지 않았다. DB에 쌓아 두고 담당자가 확인하는 구조다.
   * 로그인하지 않아도 보낼 수 있다 — 도입을 검토하는 쪽이 먼저 묻는다.
   */
  app.post("/inquiries", async (req, reply) => {
    const parsed = inquiryBody.safeParse(req.body);
    if (!parsed.success) {
      return reply.code(400).send({
        error: parsed.error.issues[0]?.message ?? "입력을 확인하십시오.",
      });
    }
    const q = parsed.data;

    // 이미지를 먼저 디코딩한다. 용량이 넘치면 문의 자체를 저장하지 않는다.
    const decoded: Array<{ name: string; mime: string; buf: Buffer }> = [];
    for (const f of q.files ?? []) {
      const buf = Buffer.from(f.dataBase64, "base64");
      if (buf.length === 0) {
        return reply.code(400).send({ error: `${f.name} 파일을 읽지 못했습니다.` });
      }
      if (buf.length > MAX_BYTES) {
        return reply.code(413).send({
          error: `${f.name}이(가) 2MB를 넘습니다. 캡처를 줄여 첨부하십시오.`,
        });
      }
      decoded.push({ name: f.name, mime: f.mime, buf });
    }

    const u = await currentUser(req);
    const info = db.prepare(
      "INSERT INTO inquiries (user_id,created_at,kind,email,name,org,subject,body) " +
      "VALUES (?,?,?,?,?,?,?,?)",
    ).run(
      u?.id ?? null, now(), q.kind, q.email.trim().toLowerCase(), q.name.trim(),
      q.org?.trim() || null, q.subject.trim(), q.body.trim(),
    );
    const inquiryId = Number(info.lastInsertRowid);

    const addFile = db.prepare(
      "INSERT INTO inquiry_files (inquiry_id,name,mime,bytes,data) VALUES (?,?,?,?,?)",
    );
    for (const f of decoded) {
      addFile.run(inquiryId, f.name, f.mime, f.buf.length, f.buf);
    }

    // 판정에 딸린 요청이면 보고서 요청 내역에도 남긴다. 컨설턴트는 문의함이
    // 아니라 이 목록을 보고 일한다.
    if (q.analysisId) {
      const owns = db
        .prepare("SELECT id FROM analyses WHERE id = ?")
        .get(q.analysisId) as { id: number } | undefined;
      if (owns) {
        db.prepare(
          "INSERT INTO report_requests " +
          "(analysis_id,created_at,origin,requested_by,requester_name,note,inquiry_id) " +
          "VALUES (?,?,'customer',?,?,?,?)",
        ).run(q.analysisId, now(), u?.id ?? null, q.name.trim(),
              q.requestNote?.trim() || null, inquiryId);
      }
    }
    return reply.send({ ok: true, files: decoded.length });
  });

  /** 내 문의 내역 · 로그인한 계정으로 보낸 것만 보인다.
   *
   * 로그인 없이 보낸 문의는 user_id가 비어 있어 여기 뜨지 않는다. 이메일로
   * 이어 붙이면 남이 그 주소를 적어 보낸 글까지 보이게 되므로 하지 않는다.
   */
  app.get("/inquiries", async (req, reply) => {
    const u = await requireUser(req, reply);
    if (!u) return;
    const rows = db.prepare(
      "SELECT id, created_at, kind, subject, body, handled FROM inquiries " +
      "WHERE user_id = ? ORDER BY id DESC LIMIT 100",
    ).all(u.id) as Array<{
      id: number; created_at: string; kind: string;
      subject: string; body: string; handled: number;
    }>;
    const filesOf = db.prepare(
      "SELECT id, name, mime, bytes FROM inquiry_files WHERE inquiry_id = ? ORDER BY id",
    );
    const repliesOf = db.prepare(
      "SELECT id, created_at, author_name, is_admin, body FROM inquiry_replies " +
      "WHERE inquiry_id = ? ORDER BY id",
    );
    return reply.send({
      items: rows.map((r) => ({
        id: r.id, createdAt: r.created_at, kind: r.kind,
        subject: r.subject, body: r.body, handled: !!r.handled,
        files: filesOf.all(r.id) as Array<{
          id: number; name: string; mime: string; bytes: number;
        }>,
        replies: (repliesOf.all(r.id) as Array<{
          id: number; created_at: string; author_name: string;
          is_admin: number; body: string;
        }>).map((x) => ({
          id: x.id, createdAt: x.created_at, author: x.author_name,
          isAdmin: !!x.is_admin, body: x.body,
        })),
      })),
    });
  });

  /** 문의에 이어 쓰기 · 보낸 본인만 쓸 수 있다. */
  /** 보고서 요청 내역 · 컨설턴트·분석가 화면.
   *
   * 한 자리에 **요청과 산출을 함께** 둔다. 고객이 요청했는데 아직 안 만든
   * 건이 맨 위로 오도록 미생성 먼저, 그 안에서 최신순으로 세운다.
   */
  app.get("/report-requests", async (req, reply) => {
    const u = await requireUser(req, reply);
    if (!u) return;
    if (u.tier === "customer") {
      return reply.code(403).send({ error: "컨설턴트 화면입니다." });
    }
    const rows = db.prepare(
      "SELECT a.id AS analysis_id, a.created_at AS analyzed_at," +
      "       a.name AS chem_name, a.cas, a.smiles, a.grade, a.withheld," +
      "       r.id, r.created_at, r.origin, r.requester_name," +
      "       r.note, r.inquiry_id, r.generated_at, r.generator_name," +
      "       r.generated_kind " +
      "FROM analyses a " +
      "LEFT JOIN report_requests r ON r.analysis_id = a.id " +
      // 요청이 들어왔는데 아직 안 만든 것 → 요청 있는 것 → 나머지
      "ORDER BY (r.id IS NULL), (r.generated_at IS NOT NULL), a.id DESC " +
      "LIMIT 200",
    ).all() as Array<Record<string, unknown>>;
    return reply.send({
      items: rows.map((r) => ({
        id: r.id ?? null,
        analysisId: r.analysis_id,
        createdAt: r.created_at ?? r.analyzed_at,
        origin: r.origin,
        requesterName: r.requester_name,
        note: r.note,
        inquiryId: r.inquiry_id,
        generatedAt: r.generated_at,
        generatorName: r.generator_name,
        generatedKind: r.generated_kind,
        chemicalName: r.chem_name,
        cas: r.cas,
        smiles: r.smiles,
        grade: r.grade,
        withheld: Boolean(r.withheld),
      })),
    });
  });

  /** 이미 만든 보고서 · 판정 한 건에 대해 마지막으로 만든 문서를 돌려준다.
   *
   * 보고서는 만든 그대로 `report_requests.html` 에 남는다. 다시 보는 일에
   * 모델 서비스를 부르지 않는 이유는 두 가지다 — 느리고, 그 사이 양식이
   * 바뀌면 **건넨 문서와 달라진다.**
   */
  /** 고객 실측 · 등록.
   *
   * 고객과 컨설턴트가 올린다. 분석가는 올리지 않는다 — 이 값은 **밖에서
   * 들어오는 자료**이고, 모델을 재는 기준이라 모델을 고치는 사람이 직접
   * 채워 넣을 자리가 아니다.
   */
  app.post("/analyses/:id/measurements", async (req, reply) => {
    const u = await requireUser(req, reply);
    if (!u) return;
    const id = Number((req.params as { id: string }).id);
    const an = db.prepare("SELECT id FROM analyses WHERE id = ?").get(id);
    if (!an) return reply.code(404).send({ error: "판정 기록이 없습니다." });

    const parsed = z.object({
      result: z.enum(["Active", "Inactive"]),
      endpoint: z.string().max(60).nullish(),
      method: z.string().max(120).nullish(),
      source: z.string().max(200).nullish(),
      note: z.string().max(2000).nullish(),
    }).safeParse(req.body);
    if (!parsed.success) {
      return reply.code(400).send({ error: "실험 결과를 확인하십시오." });
    }
    const m = parsed.data;
    const info = db.prepare(
      "INSERT INTO measurements " +
      "(analysis_id,created_at,submitted_by,submitter_name,submitter_tier," +
      " result,endpoint,method,source,note) " +
      "VALUES (?,?,?,?,?,?,?,?,?,?)",
    ).run(id, now(), u.id, u.name,
          // 분석가가 올릴 일은 없지만, 올린다면 켐토피아 쪽으로 센다.
          u.tier === "customer" ? "customer" : "consultant",
          m.result, m.endpoint ?? null, m.method ?? null,
          m.source ?? null, m.note ?? null);
    return reply.send({ id: Number(info.lastInsertRowid) });
  });

  /** 이 판정에 올라온 실측들. */
  app.get("/analyses/:id/measurements", async (req, reply) => {
    const u = await requireUser(req, reply);
    if (!u) return;
    const id = Number((req.params as { id: string }).id);
    const rows = db.prepare(
      "SELECT id, created_at, submitter_name, submitter_tier, result, endpoint, " +
      "       method, source, note " +
      "FROM measurements WHERE analysis_id = ? ORDER BY id DESC",
    ).all(id) as Array<Record<string, unknown>>;
    return reply.send({
      items: rows.map((r) => ({
        id: r.id, createdAt: r.created_at, submitterName: r.submitter_name,
        submitterTier: r.submitter_tier,
        result: r.result, endpoint: r.endpoint, method: r.method,
        source: r.source, note: r.note,
      })),
    });
  });

  /** 실측 한 줄 삭제 · 올린 사람과 컨설턴트만. */
  app.delete("/measurements/:id", async (req, reply) => {
    const u = await requireUser(req, reply);
    if (!u) return;
    const id = Number((req.params as { id: string }).id);
    const row = db.prepare("SELECT submitted_by FROM measurements WHERE id = ?")
      .get(id) as { submitted_by: number | null } | undefined;
    if (!row) return reply.code(404).send({ error: "없는 기록입니다." });
    const mine = row.submitted_by === u.id;
    if (!mine && u.tier !== "consultant" && u.role !== "admin") {
      return reply.code(403).send({ error: "올린 사람만 지울 수 있습니다." });
    }
    db.prepare("DELETE FROM measurements WHERE id = ?").run(id);
    return reply.send({ ok: true });
  });

  /** 판정 기록 **전체** · 모델 진단의 세 번째 기준.
   *
   * 이 서비스에서 돌린 판정이 **자동으로** 다 올라온다. 실측값도
   * 자동으로 붙는다 — 아무도 저장을 누르지 않아도 된다. 두 경로다.
   *
   *   참조표  Tox21 이 세포 시험으로 재 둔 값. 돌린 물질이 참조표에
   *           있으면 그 라벨이 그대로 실측이 된다.
   *   제출    고객·컨설턴트가 직접 올린 시험 결과. 있으면 **이쪽이
   *           이긴다** — 그 물질을 직접 잰 사람의 값이 더 구체적이다.
   *
   * 둘 다 없으면 비어 있다. 비어 있는 건은 혼동행렬에서 빠지고
   * 「실측 없음」으로 남는다 — **모르는 것을 Inactive 로 적지 않는다.**
   *
   * 고객인지 컨설턴트인지는 **판정을 돌린 계정의 층위**로 가른다.
   * 이름이 아니라 층위를 쓰는 이유는, 읽는 쪽이 알아야 하는 것이
   * 「누가」가 아니라 「고객이 직접 돌린 건인가」이기 때문이다.
   */
  app.get("/measurements", async (req, reply) => {
    const u = await requireUser(req, reply);
    if (!u) return;
    if (u.tier === "customer") {
      return reply.code(403).send({ error: "분석가·컨설턴트 화면입니다." });
    }
    const rows = db.prepare(
      "SELECT a.id AS analysis_id, a.created_at, a.name AS chem_name, a.cas," +
      "       a.smiles, a.grade, a.probability, a.withheld," +
      "       u.tier AS owner_tier," +
      "       COUNT(m.id) AS n," +
      "       MAX(CASE WHEN m.result = 'Active' THEN 1 ELSE 0 END) AS actual_active," +
      "       GROUP_CONCAT(DISTINCT m.submitter_tier) AS tiers " +
      "FROM analyses a " +
      "LEFT JOIN users u ON u.id = a.user_id " +
      "LEFT JOIN measurements m ON m.analysis_id = a.id " +
      "GROUP BY a.id ORDER BY a.id DESC LIMIT 500",
    ).all() as Array<Record<string, unknown>>;

    // 참조표 조회는 **한 번에** 묶는다. 500건이 와도 호출은 한 번이고,
    // 모델 쪽은 SMILES 를 정규화해 사전에서 찾을 뿐이라 추론이 돌지
    // 않는다. 모델 서비스가 죽어 있어도 목록 자체는 떠야 하므로
    // 실패하면 빈 사전으로 내려간다.
    let ref: Record<string, ActualLabel> = {};
    try {
      const uniq = [...new Set(rows.map((r) => String(r.smiles ?? "")).filter(Boolean))];
      if (uniq.length) ref = (await model.actualLabels(uniq)).items ?? {};
    } catch { /* 참조표 없이 목록만 보여 준다 */ }

    return reply.send({
      items: rows.map((r) => {
        const hit = ref[String(r.smiles ?? "")];
        const submitted = Number(r.n ?? 0) > 0
          ? (r.actual_active ? "Active" : "Inactive")
          : null;
        return {
          analysisId: r.analysis_id,
          createdAt: r.created_at,
          chemicalName: r.chem_name, cas: r.cas, smiles: r.smiles,
          grade: r.grade, probability: r.probability,
          withheld: Boolean(r.withheld),
          // 판정을 돌린 쪽 · 'customer' | 'consultant' | 'analyst'
          ownerTier: r.owner_tier ?? null,
          n: Number(r.n ?? 0),
          // 제출값이 먼저, 없으면 참조표. 둘 다 없으면 null.
          actual: submitted ?? hit?.actual ?? null,
          actualSource: submitted ? "submitted" : hit ? "reference" : null,
          measuredBy: String(r.tiers ?? "").split(",").filter(Boolean),
          // 참조표에서 온 건만 채워진다 — 어느 물질로 맞췄는지,
          // 그 물질이 **학습에 쓰인 것인지** 읽는 쪽이 알아야 한다.
          molId: hit?.molId ?? null,
          labelConfidence: hit?.labelConfidence ?? null,
          measuredCount: hit?.measuredCount ?? null,
          inTrainingSet: hit?.inTrainingSet ?? null,
        };
      }),
    });
  });

  app.get("/analyses/:id/report", async (req, reply) => {
    const u = await requireUser(req, reply);
    if (!u) return;
    if (u.tier === "customer") {
      return reply.code(403).send({ error: "컨설턴트 화면입니다." });
    }
    const id = Number((req.params as { id: string }).id);
    // **양식마다 한 건씩** 돌려준다. Screening Report 와 QPRF 는 서로 다른
    // 문서라 둘 다 만들어 둘 수 있는데, 최신 하나만 주면 나중에 만든
    // 쪽이 먼저 만든 쪽을 가려 버린다.
    const rows = db.prepare(
      "SELECT html, filename, generated_kind, generated_at, generator_name, fields " +
      "FROM report_requests " +
      "WHERE analysis_id = ? AND generated_at IS NOT NULL AND html IS NOT NULL " +
      "ORDER BY generated_at DESC, id DESC",
    ).all(id) as Array<Record<string, unknown>>;

    const seen = new Set<string>();
    const documents = rows.filter((r) => {
      const k = String(r.generated_kind ?? "");
      if (seen.has(k)) return false;
      seen.add(k);
      return true;
    }).map((r) => {
      let fields: unknown = null;
      try { fields = r.fields ? JSON.parse(String(r.fields)) : null; } catch { fields = null; }
      return {
        html: r.html,
        filename: r.filename,
        kind: r.generated_kind,
        generatedAt: r.generated_at,
        generatorName: r.generator_name,
        fields,
      };
    });
    // 예전 호출부를 위해 최신 한 건도 같이 둔다.
    return reply.send({ documents, document: documents[0] ?? null });
  });

  app.post("/inquiries/:id/replies", async (req, reply) => {
    const u = await requireUser(req, reply);
    if (!u) return;
    const parsed = z.object({
      body: z.string().min(2, "내용을 입력하십시오.").max(4000),
    }).safeParse(req.body);
    if (!parsed.success) {
      return reply.code(400).send({
        error: parsed.error.issues[0]?.message ?? "입력을 확인하십시오.",
      });
    }
    const id = Number((req.params as { id: string }).id);
    const own = db.prepare("SELECT id FROM inquiries WHERE id = ? AND user_id = ?")
      .get(id, u.id) as { id: number } | undefined;
    if (!own) return reply.code(404).send({ error: "문의를 찾을 수 없습니다." });

    db.prepare(
      "INSERT INTO inquiry_replies (inquiry_id,created_at,author_user_id,author_name,is_admin,body) " +
      "VALUES (?,?,?,?,0,?)",
    ).run(id, now(), u.id, u.name, parsed.data.body.trim());
    // 회원이 다시 물으면 담당자가 볼 것이 생긴 것이다
    db.prepare("UPDATE inquiries SET handled = 0 WHERE id = ?").run(id);
    return reply.send({ ok: true });
  });

  /** 첨부 이미지 · 보낸 본인만 받을 수 있다. */
  app.get("/inquiries/:id/files/:fileId", async (req, reply) => {
    const u = await requireUser(req, reply);
    if (!u) return;
    const { id, fileId } = req.params as { id: string; fileId: string };
    const row = db.prepare(
      "SELECT f.mime, f.name, f.data FROM inquiry_files f " +
      "JOIN inquiries q ON q.id = f.inquiry_id " +
      "WHERE f.id = ? AND f.inquiry_id = ? AND q.user_id = ?",
    ).get(Number(fileId), Number(id), u.id) as
      { mime: string; name: string; data: Uint8Array } | undefined;
    if (!row) return reply.code(404).send({ error: "파일을 찾을 수 없습니다." });

    return reply
      .header("Content-Type", row.mime)
      .header("X-Content-Type-Options", "nosniff")
      .header("Content-Disposition",
              `inline; filename*=UTF-8''${encodeURIComponent(row.name)}`)
      .header("Cache-Control", "private, max-age=600")
      .send(Buffer.from(row.data));
  });

  app.get("/public/model-info", async (_req, reply) => {
    try {
      return reply.send(await model.modelInfo());
    } catch (e) {
      return reply.code((e as ModelError).status ?? 502).send({ error: (e as Error).message });
    }
  });
}
