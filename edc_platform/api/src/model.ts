/** 모델 서비스 호출
 *
 * 이 파일이 Python 서비스와의 유일한 접점이다. 모델을 교체하거나 다른
 * 호스트로 옮겨도 여기만 바뀐다.
 */
import { config } from "./config.js";

export class ModelError extends Error {
  constructor(message: string, readonly status = 502) {
    super(message);
  }
}

/** `timeoutMs` 는 기본 60초다. 판정 한 건이 그 안에 끝나기 때문이다.
 *  밖에 조회를 나가는 경로(ECHA 등록·CTX 조회)는 그보다 오래 걸려
 *  부르는 쪽에서 늘려 준다. */
async function call<T>(
  path: string,
  init?: RequestInit,
  timeoutMs = 60_000,
): Promise<T> {
  let res: Response;
  try {
    res = await fetch(config.modelUrl + path, {
      ...init,
      headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
      signal: AbortSignal.timeout(timeoutMs),
    });
  } catch (e) {
    throw new ModelError(
      `모델 서비스에 연결할 수 없습니다 (${config.modelUrl}). ` +
      `서비스가 실행 중인지 확인하십시오.`,
    );
  }
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body?.detail) detail = body.detail;
    } catch { /* 본문이 JSON이 아니면 상태코드만 쓴다 */ }
    // 422는 입력 문제이므로 그대로 사용자에게 전달한다
    throw new ModelError(detail, res.status === 422 ? 422 : 502);
  }
  return (await res.json()) as T;
}

/** 바이너리 응답 · PDF·zip 은 JSON 이 아니다.
 *
 *  `call()` 은 본문을 JSON 으로 읽으므로 쓸 수 없다. 파일 이름은 모델
 *  서비스가 `X-Filename` 헤더로 알려 준다.
 */
async function callBinary(
  path: string,
  init?: RequestInit,
): Promise<{ data: Buffer; contentType: string; filename: string }> {
  let res: Response;
  try {
    res = await fetch(config.modelUrl + path, {
      ...init,
      headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
      // PDF 는 브라우저를 띄워 장마다 렌더하므로 판정보다 오래 걸린다.
      signal: AbortSignal.timeout(180_000),
    });
  } catch {
    throw new ModelError(
      `모델 서비스에 연결할 수 없습니다 (${config.modelUrl}).`);
  }
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body?.detail) detail = body.detail;
    } catch { /* JSON 이 아니면 상태코드만 */ }
    throw new ModelError(detail, res.status === 422 ? 422 : 502);
  }
  return {
    data: Buffer.from(await res.arrayBuffer()),
    contentType: res.headers.get("content-type") ?? "application/octet-stream",
    filename: res.headers.get("x-filename") ?? "report.pdf",
  };
}


export const model = {
  health: () => call<Record<string, unknown>>("/health"),
  /** MACCS 비트 하나가 이 분자의 어디를 가리키는가. */
  maccsBit: (bit: number, smiles: string) =>
    call<MaccsBit>(`/maccs-bit?bit=${bit}&smiles=${encodeURIComponent(smiles)}`),
  structure: (smiles: string, w = 300, h = 230) =>
    call<{ svg: string }>(
      `/structure?smiles=${encodeURIComponent(smiles)}&w=${w}&h=${h}`),
  identify: (body: unknown) =>
    call<Record<string, unknown>>("/identify", { method: "POST", body: JSON.stringify(body) }),
  assess: (body: unknown) =>
    call<Assessment>("/assess", { method: "POST", body: JSON.stringify(body) }),
  report: (body: unknown) =>
    call<{ kind: string; filename: string; html: string }>("/report", {
      method: "POST", body: JSON.stringify(body),
    }),
  /** 만들어 둔 보고서 HTML 을 PDF 로 바꾼다. 여러 건이면 zip 이 온다. */
  pdf: (items: { filename: string; html: string }[]) =>
    callBinary("/pdf", { method: "POST", body: JSON.stringify({ items }) }),
  modelInfo: () => call<Record<string, unknown>>("/model-info"),
  xaiGlobal: () => call<Record<string, unknown>>("/xai-global"),
  regulatory: () => call<Record<string, unknown>>("/regulatory"),
  errors: (qs: string) => call<Record<string, unknown>>("/errors" + (qs ? "?" + qs : "")),
  errorDetail: (qs: string) => call<Record<string, unknown>>("/error-detail?" + qs),
  actualLabels: (smiles: string[]) =>
    call<{ items: Record<string, ActualLabel> }>("/actual-labels", {
      method: "POST", body: JSON.stringify({ smiles }),
    }),

  // 외부자료 연계 · ECHA 등록과 CTX 조회
  externalStatus: () => call<Record<string, unknown>>("/external/status"),
  externalCtxKey: (key: string) =>
    call<Record<string, unknown>>("/external/ctx-key", {
      method: "POST", body: JSON.stringify({ key }),
    }),
  externalCtxTest: () =>
    call<Record<string, unknown>>("/external/ctx-test", { method: "POST" }),
  /** 작성 양식 엑셀. 이름은 `X-Filename` 에 백분율 인코딩되어 온다. */
  externalTemplate: () => callBinary("/external/echa-template"),
  /** 올린 엑셀·CSV 로 ECHA 참조표를 다시 만든다. 구조 조회가 섞여
   *  있어 44행에 1분 가까이 걸린다 — `call` 의 60초로는 모자란다. */
  externalEcha: (body: { filename: string; dataBase64: string }) =>
    call<Record<string, unknown>>("/external/echa", {
      method: "POST", body: JSON.stringify(body),
    }, 600_000),
  externalEchaRestore: (name: string) =>
    call<Record<string, unknown>>("/external/echa-restore", {
      method: "POST", body: JSON.stringify({ name }),
    }),
};

/** 참조표에 재어 둔 실측 라벨. 참조표에 없는 물질은 아예 오지 않는다. */
export type ActualLabel = {
  molId: string;
  actual: "Active" | "Inactive";
  labelConfidence: string | null;
  measuredCount: number | null;
  inTrainingSet: boolean;
};

/** MACCS 비트 한 개의 구조. `svg` 는 맞는 원자를 칠한 분자 그림이다. */
export type MaccsBit = {
  bit: number;
  label: string | null;
  smarts: string | null;
  svg: string;
  nMatches: number;
  note: string;
};

/** 모델 서비스가 돌려주는 판정 결과. schema.py의 Assessment와 대응한다. */
export type Assessment = {
  identity: {
    ok: boolean; cas: string | null; chemicalName: string | null;
    formula: string | null; smiles: string; inchi: string | null;
    inchikey: string | null; stereoDescription: string | null;
    molWeight: number | null; nHeavyAtoms: number | null; nRings: number | null;
    warnings: string[]; structureSvg: string | null;
    qprfSection1: Record<string, string>;
  };
  overallLabel: string;
  overallProbability: number;
  grade: string | null;
  gradeDisplay: string;
  withheld: boolean;
  withheldReasons: string[];
  action: string;
  tLow: number; tHigh: number;
  endpoints: EndpointPrediction[];
  nrEndpoints: EndpointPrediction[];
  lbdEndpoints: EndpointPrediction[];
  nActiveNr: number;
  pathwayPositive: boolean;
  lbdPositive: boolean;
  riskFlag: { name: string; description: string };
  ad: AdResult;
  analogs: Analog[];
  uncertainty: {
    sentences: string[];
    analogConfidenceCounts: Record<string, number>;
    endpointRecall: number | null; endpointAuprc: number | null;
    localAccuracy: number | null; analogAgreement: number | null;
    inTrainingSet: boolean; trainingActualLabel: string | null;
    riskFlagConsistent: boolean; unassignedStereocenter: boolean;
  };
  qprf: { predictedValue: string; probability: string; result: string };
  overallModelName: string;
  qmrfId: string;
  isDummy: boolean;
  charts?: {
    radar: string; scaleBar: string; miniHeatmap: string;
    distributions: Array<{ column: string; label: string; svg: string }>;
    gauges: Array<{ label: string; value: number; min: number; max: number; pct: number; out_of_range: boolean }>;
  };
};

export type EndpointPrediction = {
  endpoint: string; shorthand: string; targetFull: string; label: string;
  probability: number; potency: string; isActive: boolean; isLbd: boolean;
  classification: string; modelName: string;
};

export type AdResult = {
  within: boolean; verdictKo: string; verdictEn: string;
  failedMethods: string[]; methodsApplied: string[]; reasons: string[];
  descriptorRangeOk: boolean; outOfRange: string[];
  fragmentsCovered: boolean; novelBits: number[];
  maxSimilarity: number; similarityThreshold: number;
  leverage: number | null; leverageThreshold: number | null;
  euclideanMax: number | null; euclideanTrainMax: number | null;
  rareElements: string[]; rareElementMinCount: number | null;
  imputedDescriptors: string[];
  breakdown: Array<{ method: string; label: string; applied: boolean; passed: boolean; detail: string }>;
};

export type Analog = {
  smiles: string; actual: string; predicted: string; hasPrediction: boolean;
  correct: boolean | null; correctKo: string; inTrainingSet: boolean;
  similarity: number; labelConfidence: string; reference: string;
  molId: string | null; name: string | null; cas: string | null;
  isSelf: boolean; svg: string;
};
