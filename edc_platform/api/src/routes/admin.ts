/** 관리자 라우트 · 운영 현황 · 문의 처리 · 회원 관리
 *
 * 모든 경로가 requireAdmin을 지난다. 화면에서 메뉴를 숨기는 것만으로는
 * 막을 수 없다 — 주소를 직접 치면 그만이므로 API에서 막는다.
 */
import type { FastifyInstance } from "fastify";
import { z } from "zod";
import { db, now } from "../db/index.js";
import { requireAdmin } from "../auth.js";
import { toJson, type AnalysisRow } from "./analyses.js";

type Count = { n: number };
const count = (sql: string) => (db.prepare(sql).get() as Count).n;

export default async function adminRoutes(app: FastifyInstance) {
  /** 운영 현황 요약 */
  app.get("/admin/overview", async (req, reply) => {
    const u = await requireAdmin(req, reply);
    if (!u) return;

    const grades = db.prepare(
      "SELECT COALESCE(grade,'판정 보류') g, COUNT(*) n FROM analyses " +
      "GROUP BY COALESCE(grade,'판정 보류')",
    ).all() as Array<{ g: string; n: number }>;

    const daily = db.prepare(
      "SELECT substr(created_at,1,10) d, COUNT(*) n FROM analyses " +
      "GROUP BY substr(created_at,1,10) ORDER BY d DESC LIMIT 14",
    ).all() as Array<{ d: string; n: number }>;

    const topUsers = db.prepare(
      "SELECT u.id, u.email, u.name, u.org, u.credits, COUNT(a.id) n " +
      "FROM users u LEFT JOIN analyses a ON a.user_id = u.id " +
      "GROUP BY u.id ORDER BY n DESC, u.id LIMIT 5",
    ).all() as Array<Record<string, unknown>>;

    return reply.send({
      users: count("SELECT COUNT(*) n FROM users"),
      admins: count("SELECT COUNT(*) n FROM users WHERE role = 'admin'"),
      analyses: count("SELECT COUNT(*) n FROM analyses"),
      withheld: count("SELECT COUNT(*) n FROM analyses WHERE withheld = 1"),
      creditsUsed: count(
        "SELECT COALESCE(SUM(credits_used),0) n FROM analyses"),
      creditsLeft: count("SELECT COALESCE(SUM(credits),0) n FROM users"),
      inquiriesOpen: count("SELECT COUNT(*) n FROM inquiries WHERE handled = 0"),
      inquiriesAll: count("SELECT COUNT(*) n FROM inquiries"),
      grades, daily, topUsers,
    });
  });

  /** 알림 목록
   *
   * 알림을 따로 쌓지 않는다. 미처리 문의와 신규 가입처럼 이미 있는 데이터에서
   * 그때그때 만들어 낸다. 별도 테이블에 복사해 두면 원본이 바뀌었는데 알림은
   * 남아 있는 상황이 생긴다. 읽음 표시만 저장한다.
   */
  app.get("/admin/notifications", async (req, reply) => {
    const u = await requireAdmin(req, reply);
    if (!u) return;

    type Item = {
      kind: "inquiry" | "signup";
      refId: number; title: string; detail: string; at: string; href: string;
      read: boolean;
    };

    /* 마지막 활동 시각까지 함께 읽는다. 읽음 표시 뒤에 회원이 다시 글을
       올리면 새 알림으로 다시 떠야 한다. */
    const open = db.prepare(
      "SELECT q.id, q.created_at, q.kind, q.subject, q.name, " +
      "  (SELECT COUNT(*) FROM inquiry_replies r WHERE r.inquiry_id = q.id) replies, " +
      "  MAX(q.created_at, COALESCE(" +
      "    (SELECT MAX(created_at) FROM inquiry_replies r WHERE r.inquiry_id = q.id)," +
      "    q.created_at)) last_at " +
      "FROM inquiries q WHERE q.handled = 0 ORDER BY q.id DESC LIMIT 30",
    ).all() as Array<{
      id: number; created_at: string; kind: string; subject: string;
      name: string; replies: number; last_at: string;
    }>;

    const joined = db.prepare(
      "SELECT id, created_at, name, email FROM users " +
      "WHERE role = 'user' AND created_at >= ? ORDER BY id DESC LIMIT 20",
    ).all(new Date(Date.now() - 7 * 24 * 3600 * 1000).toISOString().slice(0, 19)) as
      Array<{ id: number; created_at: string; name: string; email: string }>;

    const readAt = db.prepare(
      "SELECT read_at FROM notification_reads WHERE user_id = ? AND kind = ? AND ref_id = ?",
    );
    /** since 이후에 새 활동이 있으면 다시 읽지 않은 것으로 본다 */
    const read = (kind: string, id: number, since?: string) => {
      const row = readAt.get(u.id, kind, id) as { read_at: string } | undefined;
      if (!row) return false;
      return since === undefined ? true : row.read_at >= since;
    };

    const items: Item[] = [
      ...open.map((q) => ({
        kind: "inquiry" as const,
        refId: q.id,
        title: q.replies > 0 ? "문의에 새 글이 달렸습니다" : "새 문의가 접수되었습니다",
        detail: `${q.kind} · ${q.subject} · ${q.name}`,
        at: q.last_at,
        href: "/admin/inquiries",
        read: read("inquiry", q.id, q.last_at),
      })),
      ...joined.map((m) => ({
        kind: "signup" as const,
        refId: m.id,
        title: "새 회원이 가입했습니다",
        detail: `${m.name} · ${m.email}`,
        at: m.created_at,
        href: "/admin/users",
        read: read("signup", m.id),
      })),
    ].sort((a, b) => (a.at < b.at ? 1 : -1));

    return reply.send({
      items,
      unread: items.filter((i) => !i.read).length,
    });
  });

  /** 읽음 표시 · 하나 또는 전부 */
  app.post("/admin/notifications/read", async (req, reply) => {
    const u = await requireAdmin(req, reply);
    if (!u) return;
    const parsed = z.object({
      items: z.array(z.object({
        kind: z.enum(["inquiry", "signup"]),
        refId: z.number().int(),
      })).max(100),
    }).safeParse(req.body);
    if (!parsed.success) return reply.code(400).send({ error: "입력을 확인하십시오." });

    const mark = db.prepare(
      "INSERT OR REPLACE INTO notification_reads (user_id,kind,ref_id,read_at) " +
      "VALUES (?,?,?,?)",
    );
    const ts = now();
    for (const it of parsed.data.items) mark.run(u.id, it.kind, it.refId, ts);
    return reply.send({ ok: true });
  });

  /** 문의 목록 · 전체 사용자의 문의를 본다. */
  app.get("/admin/inquiries", async (req, reply) => {
    const u = await requireAdmin(req, reply);
    if (!u) return;
    const q = z.object({
      handled: z.enum(["0", "1", "all"]).default("all"),
    }).safeParse(req.query);
    const filter = q.success ? q.data.handled : "all";

    const where = filter === "all" ? "" : `WHERE q.handled = ${filter === "1" ? 1 : 0}`;
    const rows = db.prepare(
      "SELECT q.id, q.created_at, q.kind, q.email, q.name, q.org, q.subject, " +
      "       q.body, q.handled, q.user_id " +
      `FROM inquiries q ${where} ORDER BY q.handled, q.id DESC LIMIT 200`,
    ).all() as Array<{
      id: number; created_at: string; kind: string; email: string; name: string;
      org: string | null; subject: string; body: string; handled: number;
      user_id: number | null;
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
        id: r.id, createdAt: r.created_at, kind: r.kind, email: r.email,
        name: r.name, org: r.org, subject: r.subject, body: r.body,
        handled: !!r.handled, member: r.user_id !== null,
        files: filesOf.all(r.id),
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

  /** 답변 등록
   *
   * 답변을 쓰면 처리 완료로 표시한다. 회신했다는 사실과 처리 상태가 따로 놀면
   * 담당자가 두 번 일한다. 회원이 다시 쓰면 그쪽에서 미처리로 되돌린다.
   *
   * 계정 없이 보낸 문의에는 답변이 남더라도 읽을 사람이 없다. 그 경우는
   * 화면에서 메일 회신을 안내한다.
   */
  app.post("/admin/inquiries/:id/replies", async (req, reply) => {
    const u = await requireAdmin(req, reply);
    if (!u) return;
    const parsed = z.object({
      body: z.string().min(2, "답변 내용을 입력하십시오.").max(4000),
    }).safeParse(req.body);
    if (!parsed.success) {
      return reply.code(400).send({
        error: parsed.error.issues[0]?.message ?? "입력을 확인하십시오.",
      });
    }
    const id = Number((req.params as { id: string }).id);
    const q = db.prepare("SELECT id FROM inquiries WHERE id = ?").get(id) as
      { id: number } | undefined;
    if (!q) return reply.code(404).send({ error: "문의를 찾을 수 없습니다." });

    db.prepare(
      "INSERT INTO inquiry_replies (inquiry_id,created_at,author_user_id,author_name,is_admin,body) " +
      "VALUES (?,?,?,?,1,?)",
    ).run(id, now(), u.id, u.name, parsed.data.body.trim());
    db.prepare("UPDATE inquiries SET handled = 1 WHERE id = ?").run(id);
    return reply.send({ ok: true });
  });

  /** 처리 표시 토글 */
  app.post("/admin/inquiries/:id/handled", async (req, reply) => {
    const u = await requireAdmin(req, reply);
    if (!u) return;
    const parsed = z.object({ handled: z.boolean() }).safeParse(req.body);
    if (!parsed.success) return reply.code(400).send({ error: "입력을 확인하십시오." });
    const { id } = req.params as { id: string };
    const info = db.prepare("UPDATE inquiries SET handled = ? WHERE id = ?")
      .run(parsed.data.handled ? 1 : 0, Number(id));
    if (!info.changes) return reply.code(404).send({ error: "문의를 찾을 수 없습니다." });
    return reply.send({ ok: true });
  });

  /** 첨부 이미지 · 관리자는 모든 문의의 첨부를 볼 수 있다. */
  app.get("/admin/inquiries/:id/files/:fileId", async (req, reply) => {
    const u = await requireAdmin(req, reply);
    if (!u) return;
    const { id, fileId } = req.params as { id: string; fileId: string };
    const row = db.prepare(
      "SELECT mime, name, data FROM inquiry_files WHERE id = ? AND inquiry_id = ?",
    ).get(Number(fileId), Number(id)) as
      { mime: string; name: string; data: Uint8Array } | undefined;
    if (!row) return reply.code(404).send({ error: "파일을 찾을 수 없습니다." });
    return reply
      .header("Content-Type", row.mime)
      .header("X-Content-Type-Options", "nosniff")
      .header("Content-Disposition",
              `inline; filename*=UTF-8''${encodeURIComponent(row.name)}`)
      .send(Buffer.from(row.data));
  });

  /** 회원 목록 */
  app.get("/admin/users", async (req, reply) => {
    const u = await requireAdmin(req, reply);
    if (!u) return;
    const rows = db.prepare(
      "SELECT u.id, u.email, u.name, u.org, u.credits, u.created_at, u.role, u.tier, " +
      "       COUNT(a.id) analyses, MAX(a.created_at) last_at " +
      "FROM users u LEFT JOIN analyses a ON a.user_id = u.id " +
      "GROUP BY u.id ORDER BY u.id",
    ).all() as Array<Record<string, unknown>>;
    return reply.send({
      items: rows.map((r) => ({
        id: r.id, email: r.email, name: r.name, org: r.org, credits: r.credits,
        createdAt: r.created_at, role: r.role,
        analyses: r.analyses, lastAt: r.last_at,
      })),
    });
  });

  /** 회원 한 명의 판정 내역
   *
   * 고객 물질 정보다. 운영 지원(문의 대응·과금 확인)에 필요한 범위에서만
   * 본다는 전제로 연다. 누가 열었는지 추적하려면 감사 로그가 따로 필요하다.
   */
  app.get("/admin/users/:id/analyses", async (req, reply) => {
    const u = await requireAdmin(req, reply);
    if (!u) return;
    const id = Number((req.params as { id: string }).id);
    const target = db.prepare(
      "SELECT id, email, name, org, credits, created_at, role, tier FROM users WHERE id = ?",
    ).get(id) as Record<string, unknown> | undefined;
    if (!target) return reply.code(404).send({ error: "회원을 찾을 수 없습니다." });

    const rows = db.prepare(
      "SELECT * FROM analyses WHERE user_id = ? ORDER BY created_at DESC, id DESC LIMIT 200",
    ).all(id) as AnalysisRow[];

    const s = db.prepare(
      "SELECT COUNT(*) n, COALESCE(SUM(credits_used),0) used, " +
      "SUM(CASE WHEN withheld = 1 THEN 1 ELSE 0 END) withheld, " +
      "SUM(CASE WHEN withheld = 0 AND grade = 'High' THEN 1 ELSE 0 END) high, " +
      "SUM(CASE WHEN withheld = 0 AND grade = 'Medium' THEN 1 ELSE 0 END) medium, " +
      "SUM(CASE WHEN withheld = 0 AND grade = 'Low' THEN 1 ELSE 0 END) low " +
      "FROM analyses WHERE user_id = ?",
    ).get(id) as Record<string, number | null>;

    return reply.send({
      user: {
        id: target.id, email: target.email, name: target.name, org: target.org,
        credits: target.credits, createdAt: target.created_at, role: target.role,
      },
      summary: {
        total: s.n ?? 0, creditsUsed: s.used ?? 0, withheld: s.withheld ?? 0,
        high: s.high ?? 0, medium: s.medium ?? 0, low: s.low ?? 0,
      },
      items: rows.map(toJson),
    });
  });

  /** 크레딧 지급·회수 · 원장에 관리자 조치로 남긴다. */
  app.post("/admin/users/:id/credits", async (req, reply) => {
    const u = await requireAdmin(req, reply);
    if (!u) return;
    const parsed = z.object({
      delta: z.number().int().min(-1000).max(1000).refine((v) => v !== 0, "0은 의미가 없습니다."),
      reason: z.string().max(120).optional(),
    }).safeParse(req.body);
    if (!parsed.success) {
      return reply.code(400).send({
        error: parsed.error.issues[0]?.message ?? "입력을 확인하십시오.",
      });
    }
    const { id } = req.params as { id: string };
    const target = db.prepare("SELECT id FROM users WHERE id = ?").get(Number(id)) as
      { id: number } | undefined;
    if (!target) return reply.code(404).send({ error: "회원을 찾을 수 없습니다." });

    const { delta, reason } = parsed.data;
    db.prepare("UPDATE users SET credits = MAX(credits + ?, 0) WHERE id = ?")
      .run(delta, target.id);
    db.prepare(
      "INSERT INTO credit_ledger (user_id,created_at,delta,reason) VALUES (?,?,?,?)",
    ).run(target.id, now(), delta,
          reason?.trim() || `관리자 조치 · ${u.name}`);
    const credits = (db.prepare("SELECT credits FROM users WHERE id = ?")
      .get(target.id) as { credits: number }).credits;
    return reply.send({ credits });
  });

  /** 관리자 권한 부여·해제
   *
   * 자기 자신은 내릴 수 없다. 마지막 관리자가 스스로를 내려 아무도 들어갈 수
   * 없게 되는 일을 막는다.
   */
  app.post("/admin/users/:id/role", async (req, reply) => {
    const u = await requireAdmin(req, reply);
    if (!u) return;
    const parsed = z.object({ role: z.enum(["user", "admin"]) }).safeParse(req.body);
    if (!parsed.success) return reply.code(400).send({ error: "입력을 확인하십시오." });
    const id = Number((req.params as { id: string }).id);
    if (id === u.id && parsed.data.role !== "admin") {
      return reply.code(400).send({ error: "자기 자신의 관리자 권한은 해제할 수 없습니다." });
    }
    const info = db.prepare("UPDATE users SET role = ? WHERE id = ?")
      .run(parsed.data.role, id);
    if (!info.changes) return reply.code(404).send({ error: "회원을 찾을 수 없습니다." });
    return reply.send({ ok: true });
  });
}
