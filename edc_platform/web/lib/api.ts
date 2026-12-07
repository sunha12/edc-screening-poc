/** API 클라이언트
 *
 * 웹은 Node API만 호출한다. 모델 서비스(Python)는 직접 부르지 않는다.
 * 크레딧 차감을 우회하는 경로를 만들지 않기 위한 것이다.
 *
 * 세션은 httpOnly 쿠키이므로 credentials: "include"가 필수다.
 */
import type {
  ReportRequest,
  AdminInquiry, AdminNotice, AdminOverview, AdminUser, AnalysisItem, Assessment, ErrorDetail, ErrorList, GlobalXai, Identity, MaccsBit, Measurement, MeasuredSubstance, Regulatory, Inquiry, ModelInfo, QueueResult, Summary, User,
  CtxCheck, EchaIngest, ExternalStatus,
} from "./types";

/** 같은 출처의 프록시 경로를 쓴다 (next.config.ts rewrites).
 *  절대 URL로 다른 호스트를 부르면 cross-site가 되어 SameSite=Lax 쿠키가
 *  전송되지 않는다. */
const BASE = process.env.NEXT_PUBLIC_API_BASE ?? "/api";

export class ApiError extends Error {
  readonly status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  /** 본문이 없으면 Content-Type을 붙이지 않는다.
   *
   * Fastify는 content-type이 application/json인데 본문이 비어 있으면
   * FST_ERR_CTP_EMPTY_JSON_BODY로 400을 준다. 로그아웃처럼 본문 없는 POST가
   * 조용히 실패해 세션이 남아 있었다. */
  const headers: Record<string, string> = {
    ...(init?.headers as Record<string, string> | undefined),
  };
  if (init?.body !== undefined && headers["Content-Type"] === undefined) {
    headers["Content-Type"] = "application/json";
  }

  let res: Response;
  try {
    res = await fetch(BASE + path, { ...init, credentials: "include", headers });
  } catch {
    throw new ApiError(
      "API 서버에 연결할 수 없습니다 (" + BASE + "). 서비스가 실행 중인지 확인하십시오.",
      0);
  }
  let body: unknown = null;
  try { body = await res.json(); } catch { /* 본문이 없을 수 있다 */ }
  if (!res.ok) {
    const msg = (body as { error?: string } | null)?.error
      ?? "요청이 실패했습니다 (" + res.status + ")";
    throw new ApiError(msg, res.status);
  }
  return body as T;
}

/** 파일을 받는 요청 · PDF·zip 은 JSON 이 아니다.
 *
 *  `req()` 는 본문을 JSON 으로 읽어 버리므로 쓸 수 없다. 오류일 때만
 *  JSON 이 오므로 그 경우를 갈라서 읽는다.
 */
async function reqFile(
  path: string,
  init?: RequestInit,
): Promise<{ blob: Blob; filename: string }> {
  const headers: Record<string, string> = {
    ...(init?.headers as Record<string, string> | undefined),
  };
  if (init?.body !== undefined && headers["Content-Type"] === undefined) {
    headers["Content-Type"] = "application/json";
  }
  let res: Response;
  try {
    res = await fetch(BASE + path, { ...init, credentials: "include", headers });
  } catch {
    throw new ApiError("API 서버에 연결할 수 없습니다 (" + BASE + ").", 0);
  }
  if (!res.ok) {
    let msg = "요청이 실패했습니다 (" + res.status + ")";
    try {
      const b = (await res.json()) as { error?: string };
      if (b?.error) msg = b.error;
    } catch { /* JSON 이 아니면 상태코드만 */ }
    throw new ApiError(msg, res.status);
  }
  return {
    blob: await res.blob(),
    filename: res.headers.get("x-filename") ?? "report.pdf",
  };
}


function post(data?: unknown): RequestInit {
  return { method: "POST", body: data === undefined ? undefined : JSON.stringify(data) };
}

export type IdentifyReq = {
  query: string;
  inputType?: "smiles" | "cas" | "name" | "molblock";
  knownCas?: string | null;
  knownName?: string | null;
  lookup?: boolean;
};

export type ReportFields = {
  kind: "screening" | "qprf" | "qprf_endpoint";
  /** kind="qprf_endpoint" 일 때 주인공이 되는 endpoint. */
  endpoint?: string;
  organization?: string;
  address?: string;
  person?: string | null;
  client?: string | null;
  date?: string | null;
  regulatoryPurpose?: string | null;
  conclusion?: string | null;
};

/** 저장해 둔 보고서 한 건. 만든 그대로를 담는다. */
export type SavedReport = {
  html: string;
  filename: string;
  /** 'screening' | 'qprf' | 'qprf:<endpoint>' — endpoint별 QPRF 는 문서가 따로다. */
  kind: string;
  generatedAt: string;
  generatorName: string | null;
  fields: Partial<Omit<ReportFields, "kind">> | null;
};

export const api = {
  health: () => req<Record<string, unknown>>("/health"),

  // 인증
  me: () => req<{ user: User }>("/me"),
  login: (email: string, password: string) =>
    req<{ user: User }>("/auth/login", post({ email, password })),
  signup: (d: {
    email: string; name: string; password: string; org?: string; agree: boolean;
  }) => req<{ user: User }>("/auth/signup", post(d)),
  /** 관리자 전용 · 관리자가 아니면 403이고 세션이 열리지 않는다 */
  adminLogin: (email: string, password: string) =>
    req<{ user: User }>("/auth/admin-login", post({ email, password })),
  logout: () => req<{ ok: boolean }>("/auth/logout", post()),
  /** MACCS 비트 하나가 이 분자의 어디인지. */
  maccsBit: (bit: number, smiles: string) =>
    req<MaccsBit>(`/maccs-bit?bit=${bit}&smiles=${encodeURIComponent(smiles)}`),
  changePassword: (current: string, next: string) =>
    req<{ ok: boolean }>("/auth/password", post({ current, next })),

  // 판정
  identify: (d: IdentifyReq) => req<Identity>("/identify", post(d)),
  assess: (d: IdentifyReq & { forceWithheld?: boolean }) =>
    req<{ analysisId: number; credits: number; assessment: Assessment }>(
      "/assess", post(d)),

  // 내역
  structure: (id: number) => req<{ svg: string }>(`/analyses/${id}/structure`),
  analyses: (q?: { limit?: number; grade?: string; q?: string }) => {
    const s = new URLSearchParams();
    if (q?.limit) s.set("limit", String(q.limit));
    if (q?.grade) s.set("grade", q.grade);
    if (q?.q) s.set("q", q.q);
    const qs = s.toString();
    return req<{ items: AnalysisItem[] }>("/analyses" + (qs ? "?" + qs : ""));
  },
  summary: () => req<Summary>("/analyses/summary"),

  // 고객 실측 · 밖에서 들어오는 자료다
  measurements: (id: number) =>
    req<{ items: Measurement[] }>("/analyses/" + id + "/measurements"),
  addMeasurement: (id: number, d: {
    result: string; endpoint?: string | null; method?: string | null;
    source?: string | null; note?: string | null;
  }) => req<{ id: number }>("/analyses/" + id + "/measurements", post(d)),
  removeMeasurement: (id: number) =>
    req<{ ok: boolean }>("/measurements/" + id, { method: "DELETE" }),
  measuredSubstances: () =>
    req<{ items: MeasuredSubstance[] }>("/measurements"),

  // 모델 진단 · 분석가 전용
  errors: (q: { cell?: string; sort?: string; limit?: number; offset?: number; q?: string }) => {
    const s = new URLSearchParams();
    for (const [k, v] of Object.entries(q)) if (v != null && v !== "") s.set(k, String(v));
    const qs = s.toString();
    return req<ErrorList>("/errors" + (qs ? "?" + qs : ""));
  },
  /** 학습셋 안이면 `molId`, 밖(ECHA 목록)이면 `smiles` 로 찾는다. */
  errorDetail: (q: { molId?: string; smiles?: string; full?: string }) => {
    const s = new URLSearchParams();
    for (const [k, v] of Object.entries(q)) if (v) s.set(k, v);
    return req<ErrorDetail>("/error-detail?" + s.toString());
  },
  analysis: (id: number) => req<{ item: AnalysisItem }>("/analyses/" + id),
  reopen: (id: number) =>
    req<{ item: AnalysisItem; assessment: Assessment }>(
      "/analyses/" + id + "/assessment"),
  removeAnalysis: (id: number) =>
    req<{ ok: boolean }>("/analyses/" + id, { method: "DELETE" }),

  // 크레딧
  topup: (amount: number) =>
    req<{ credits: number }>("/credits/topup", post({ amount })),
  ledger: () =>
    req<{
      items: Array<{
        createdAt: string; delta: number; reason: string; refId: number | null;
      }>;
    }>("/credits/ledger"),

  // 보고서 · 재발급은 크레딧을 차감하지 않는다
  reportRequests: () => req<{ items: ReportRequest[] }>("/report-requests"),
  report: (d: IdentifyReq & ReportFields & { analysisId?: number }) =>
    req<{ kind: string; filename: string; html: string }>("/report", post(d)),
  /** 이미 만들어 둔 보고서 · **양식마다 한 건씩**. 없으면 빈 배열이다. */
  /** 만들어 둔 보고서를 **PDF** 로 받는다. 여러 양식이면 zip 이 온다. */
  reportPdf: (analysisId: number, kinds: string[]) =>
    reqFile("/report/pdf", post({ analysisId, kinds })),

  reportDocument: (id: number) =>
    req<{ documents: SavedReport[]; document: SavedReport | null }>(
      "/analyses/" + id + "/report"),

  // 문의 · 로그인하지 않아도 보낼 수 있다
  inquiry: (d: {
    kind: string; email: string; name: string; org?: string;
    subject: string; body: string;
    files?: Array<{ name: string; mime: string; dataBase64: string }>;
    /** 판정 화면에서 보낸 검토 요청이면 그 판정 번호 · 보고서 요청
     *  내역에도 한 줄 남는다. */
    analysisId?: number;
    requestNote?: string;
  }) => req<{ ok: boolean; files?: number }>("/inquiries", post(d)),
  myInquiries: () => req<{ items: Inquiry[] }>("/inquiries"),
  replyInquiry: (id: number, body: string) =>
    req<{ ok: boolean }>("/inquiries/" + id + "/replies", post({ body })),

  // 관리자 · 서버에서도 role을 확인한다
  adminOverview: () => req<AdminOverview>("/admin/overview"),
  adminNotices: () => req<{ items: AdminNotice[]; unread: number }>("/admin/notifications"),
  adminMarkRead: (items: Array<{ kind: string; refId: number }>) =>
    req<{ ok: boolean }>("/admin/notifications/read", post({ items })),
  adminInquiries: (handled?: "0" | "1" | "all") =>
    req<{ items: AdminInquiry[] }>(
      "/admin/inquiries" + (handled && handled !== "all" ? "?handled=" + handled : "")),
  adminReply: (id: number, body: string) =>
    req<{ ok: boolean }>("/admin/inquiries/" + id + "/replies", post({ body })),
  adminSetHandled: (id: number, handled: boolean) =>
    req<{ ok: boolean }>("/admin/inquiries/" + id + "/handled", post({ handled })),
  adminUsers: () => req<{ items: AdminUser[] }>("/admin/users"),
  adminUserAnalyses: (id: number) =>
    req<{
      user: AdminUser; items: AnalysisItem[];
      summary: {
        total: number; creditsUsed: number; withheld: number;
        high: number; medium: number; low: number;
      };
    }>("/admin/users/" + id + "/analyses"),
  adminGrantCredits: (id: number, delta: number, reason?: string) =>
    req<{ credits: number }>("/admin/users/" + id + "/credits", post({ delta, reason })),
  adminSetRole: (id: number, role: "user" | "admin") =>
    req<{ ok: boolean }>("/admin/users/" + id + "/role", post({ role })),

  // 공개 · 로그인 없이 볼 수 있다
  modelInfo: () => req<ModelInfo>("/public/model-info"),

  /** 검토 대기함 · 컨설턴트·관리자만 열린다 (그 외 403). */
  /** 진단 데이터 · 분석가·관리자만 열린다 (그 외 403). */
  xaiGlobal: () => req<GlobalXai>("/xai/global"),
  regulatory: () => req<Regulatory>("/regulatory"),

  queue: (bucket?: string) =>
    req<QueueResult>("/queue" + (bucket && bucket !== "전체"
      ? `?bucket=${encodeURIComponent(bucket)}` : "")),

  /** 외부자료 연계 · 분석가·컨설턴트만 열린다 (그 외 403). */
  externalStatus: () => req<ExternalStatus>("/external/status"),
  /** 키를 바꾸고 **바로 점검한** 결과를 함께 받는다. 키 원문은 다시
   *  내려오지 않는다 — 가린 모양만 상태에 실린다. */
  externalCtxKey: (key: string) =>
    req<{ check: CtxCheck; status: ExternalStatus }>(
      "/external/ctx-key", post({ key })),
  externalCtxTest: () => req<CtxCheck>("/external/ctx-test", post()),
  /** 작성 양식 엑셀. 파일 이름은 한글이라 백분율 인코딩되어 온다. */
  externalTemplate: () => reqFile("/external/echa-template"),
  /** 올리면 ECHA 참조표를 **통째로 바꾼다.** 확인은 화면에서 받는다. */
  externalEcha: (d: { filename: string; dataBase64: string }) =>
    req<{ report: EchaIngest; status: ExternalStatus }>("/external/echa", post(d)),
  externalEchaRestore: (name: string) =>
    req<{ restored: Record<string, unknown>; status: ExternalStatus }>(
      "/external/echa-restore", post({ name })),
};

/** 방금 판정한 결과를 담아 둘 sessionStorage 키.
 *
 *  판정 직후 결과 화면으로 넘어갈 때 모델을 한 번 더 돌리지 않으려고 둔다.
 *  재계산은 몇 초가 걸린다.
 *
 *    v2 · 물질명·CAS 를 싣기 시작
 *    v3 · localXai(국소 기여도) · 게이지 복구
 *    v4 · 게이지를 기여 순위에서 고름
 */
const ASSESSMENT_CACHE_VERSION = 4;

export function assessmentKey(analysisId: number | string): string {
  return `edc:assessment:v${ASSESSMENT_CACHE_VERSION}:${analysisId}`;
}

/** 담아 둔 판정을 읽는다. **개발 중에는 읽지 않는다.**
 *
 *  모델 서비스를 고쳐도 탭에 남은 캐시가 옛 화면을 계속 보여 주는 바람에
 *  「서버는 고쳤는데 왜 안 바뀌냐」로 여러 번 헤맸다. 위 버전을 올리면
 *  풀리지만 **올리는 것을 기억해야 한다**는 게 문제의 뿌리다. 고치는
 *  동안에는 늘 서버에서 새로 받는 편이 낫다 — 몇 초 더 걸릴 뿐이다.
 *  배포본에서는 그대로 캐시를 쓴다.
 */
export function readAssessmentCache(analysisId: number | string): string | null {
  if (process.env.NODE_ENV !== "production") return null;
  if (typeof window === "undefined") return null;
  try {
    return sessionStorage.getItem(assessmentKey(analysisId));
  } catch {
    return null;                       // 사생활 보호 모드 등
  }
}
