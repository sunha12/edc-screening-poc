/** 검토 대기함 · 컨설턴트가 **무엇을 먼저 볼지** 정하는 라우트.
 *
 * 왜 따로 두나
 *   `/analyses` 는 「내가 낸 것」을 돌려준다. 컨설턴트는 **남이 낸 것을
 *   검토하는 사람**이라 범위가 다르다. 권한도 다르므로 라우트를 나눈다.
 *
 * 우선순위
 *   두 축을 교차시킨다 — **위험 신호**와 **모델이 아는 범위**다.
 *   둘 다 걸린 물질이 가장 먼저다. 위험해 보이는데 모델이 판단할 자격이
 *   없는 경우라, 사람이 봐야 할 이유가 가장 크다.
 *
 *     1  위험 · 적용범위 밖     양성 신호 + AD 밖
 *     2  적용범위 밖            AD 밖
 *     3  위험 신호              양성 신호
 *     4  신호 없음              나머지
 *
 *   같은 등급 안에서는 확률 내림차순이다.
 *
 * 주의 · 이 구분은 **검토 순서를 정하는 운영 규칙**이지 규제 등급이 아니다.
 *        화면에도 같은 문구를 적는다.
 */
import type { FastifyInstance } from "fastify";
import { z } from "zod";
import { db } from "../db/index.js";
import { requireUser } from "../auth.js";

/** 양성으로 볼 기준.
 *
 * 등급은 **양성에만** 붙는다(2026-11-14 기준 교체). 그래서 등급이
 * 있으면 그 자체로 양성이다. 등급이 없는 경우는 두 가지다 — 음성이거나
 * 적용범위 밖이라 등급을 내지 않은 것(withheld)이다. 뒤쪽은 확률로
 * 본다.
 */
const POS_PROB = 0.5523809790611267;

export const BUCKETS = [
  "위험 · 적용범위 밖",
  "적용범위 밖",
  "위험 신호",
  // 「정기 검토」였다. 「정기」는 주기적으로 돈다는 뜻인데 이 대기함에는
  // 주기가 없다 — 고객이 올리면 쌓이는 구조다. 이 칸의 뜻은 **위험 신호도
  // 없고 적용범위 안에도 있다**이므로 그대로 적는다.
  "신호 없음",
] as const;
export type Bucket = (typeof BUCKETS)[number];

type Row = {
  id: number; created_at: string; name: string | null; cas: string | null;
  smiles: string; grade: string | null; withheld: number;
  probability: number | null; ad_within: number | null;
  risk_flag: string | null; user_id: number; owner: string; org: string | null;
};

function bucketOf(r: Row): Bucket {
  const positive = r.grade !== null || (r.probability ?? 0) >= POS_PROB;
  // withheld 는 적용범위 밖이라 등급을 내지 않은 경우다. ad_within 과 같은 뜻으로 묶는다.
  const outside = r.withheld === 1 || r.ad_within === 0;
  if (positive && outside) return BUCKETS[0];
  if (outside) return BUCKETS[1];
  if (positive) return BUCKETS[2];
  return BUCKETS[3];
}

const listQuery = z.object({
  limit: z.coerce.number().int().min(1).max(500).default(100),
  bucket: z.enum(BUCKETS).optional(),
});

export default async function queueRoutes(app: FastifyInstance) {
  /** 검토 대기함 · 전체 판정을 우선순위로 줄 세운다.
   *
   * 열람 범위 · 컨설턴트와 관리자만. 고객 물질 정보이므로 분석가·고객에게는
   * 열지 않는다. 관리자 콘솔의 판정 내역과 같은 성격의 접근이다.
   */
  app.get("/queue", async (req, reply) => {
    const u = await requireUser(req, reply);
    if (!u) return;
    if (u.tier !== "consultant" && u.role !== "admin") {
      return reply.code(403).send({ error: "검토 대기함은 컨설턴트 화면입니다." });
    }
    const parsed = listQuery.safeParse(req.query);
    if (!parsed.success) return reply.code(400).send({ error: "조회 조건을 확인하십시오." });

    const rows = db.prepare(
      "SELECT a.id, a.created_at, a.name, a.cas, a.smiles, a.grade, a.withheld, " +
      "       a.probability, a.ad_within, a.risk_flag, a.user_id, " +
      "       u.name AS owner, u.org " +
      "  FROM analyses a JOIN users u ON u.id = a.user_id " +
      " ORDER BY a.created_at DESC",
    ).all() as Row[];

    const items = rows.map((r) => ({
      id: r.id,
      createdAt: r.created_at,
      name: r.name,
      cas: r.cas,
      smiles: r.smiles,
      grade: r.grade,
      withheld: !!r.withheld,
      probability: r.probability,
      adWithin: !!r.ad_within,
      riskFlag: r.risk_flag,
      owner: r.owner,
      org: r.org,
      bucket: bucketOf(r),
    }));

    const order = new Map(BUCKETS.map((b, i) => [b, i]));
    items.sort((a, b) =>
      (order.get(a.bucket)! - order.get(b.bucket)!) ||
      ((b.probability ?? 0) - (a.probability ?? 0)));

    const counts = Object.fromEntries(
      BUCKETS.map((b) => [b, items.filter((i) => i.bucket === b).length]),
    ) as Record<Bucket, number>;

    const picked = parsed.data.bucket
      ? items.filter((i) => i.bucket === parsed.data.bucket)
      : items;

    return reply.send({
      total: items.length,
      positive: items.filter((i) => i.bucket === BUCKETS[0] || i.bucket === BUCKETS[2]).length,
      outside: items.filter((i) => i.bucket === BUCKETS[0] || i.bucket === BUCKETS[1]).length,
      overlap: counts[BUCKETS[0]],
      counts,
      items: picked.slice(0, parsed.data.limit),
    });
  });
}
