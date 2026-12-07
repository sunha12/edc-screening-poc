/** API 응답 타입
 *
 * api/src/model.ts 와 같은 형태를 유지한다. 원본은 모델 서비스의
 * schema.py Assessment다. 세 곳의 이름이 어긋나면 화면이 조용히 깨지므로
 * 필드명을 임의로 바꾸지 않는다.
 */

export type User = {
  id: number; email: string; name: string; org: string | null;
  credits: number; created_at: string;
  role: "user" | "admin";
  /** 분석 깊이. role(관리자 권한)과 축이 다르다 — 같은 판정 결과를
   *  어디까지 펼쳐 보이는가다. */
  tier: Tier;
  /** 크레딧을 세는 상대인가 · **고객만** true.
   *
   * 서버(`auth.ts` 의 `isBillable`)가 판단해 실어 보낸다. 화면이 tier·role
   * 로 같은 규칙을 다시 쓰지 않는다 — 한쪽만 바뀌는 날이 오기 때문이다.
   * 옛 응답에는 없을 수 있어 optional 로 두고, 없으면 고객으로 본다. */
  billable?: boolean;
};

/** 분석 깊이 3층.
 *
 *   analyst     모델 내부 · Feature · SHAP · 원시 진단
 *   consultant  검토 대기함 · 물질별 근거 · 보고서 작성
 *   customer    결과 요약 · 쉬운 설명 · 다음 조치
 */
export type Tier = "analyst" | "consultant" | "customer";

export type EndpointPrediction = {
  endpoint: string; shorthand: string; targetFull: string; label: string;
  probability: number; potency: string; isActive: boolean; isLbd: boolean;
  classification: string; modelName: string;
};

export type AdBreakdown = {
  method: string; label: string; applied: boolean; passed: boolean; detail: string;
};

export type AdResult = {
  within: boolean; verdictKo: string; verdictEn: string;
  failedMethods: string[]; methodsApplied: string[]; reasons: string[];
  descriptorRangeOk: boolean; outOfRange: string[];
  fragmentsCovered: boolean; novelBits: number[]; nFragments: number;
  maxSimilarity: number; similarityThreshold: number;
  leverage: number | null; leverageThreshold: number | null;
  euclideanMax: number | null; euclideanTrainMax: number | null;
  rareElements: string[]; rareElementMinCount: number | null;
  imputedDescriptors: string[]; breakdown: AdBreakdown[];
};

/** 고객이 직접 실험해 가져온 실측 한 줄. */
export type Measurement = {
  id: number;
  createdAt: string;
  submitterName: string;
  /** 올린 쪽 · 'customer' | 'consultant' */
  submitterTier: string;
  /** 'Active' | 'Inactive' */
  result: string;
  endpoint: string | null;
  method: string | null;
  source: string | null;
  note: string | null;
};

/** 판정 기록 한 건 · 실측이 올라와 있으면 함께 담는다.
 *
 *  모델 진단의 「우리 판정 기록」 기준이 쓴다. 서비스에서 돌린 판정이
 *  전부 올라오고, 실측은 **있는 건만** 채워진다.
 */
/** MACCS 비트 한 개의 구조. `svg` 는 맞는 원자를 칠한 분자 그림이다. */
export type MaccsBit = {
  bit: number;
  label: string | null;
  smarts: string | null;
  svg: string;
  nMatches: number;
  note: string;
};

export type MeasuredSubstance = {
  analysisId: number;
  createdAt: string;
  chemicalName: string | null;
  cas: string | null;
  smiles: string;
  grade: string | null;
  probability: number;
  withheld: boolean;
  /** 판정을 돌린 쪽 · 'customer' | 'consultant' | 'analyst' */
  ownerTier: string | null;
  /** 올라온 실측 줄 수 */
  n: number;
  /** 실측 결론 · 하나라도 Active 면 Active. 실측이 없으면 null. */
  actual: string | null;
  /** 실측이 어디서 왔나 · 'reference' 는 Tox21 참조표에서 자동으로,
   *  'submitted' 는 고객·컨설턴트가 직접 올린 값. 없으면 null. */
  actualSource: "reference" | "submitted" | null;
  /** 실측을 올린 쪽 · 'customer' | 'consultant' */
  measuredBy: string[];
  /** 아래 넷은 참조표에서 온 건만 채워진다. */
  molId: string | null;
  labelConfidence: string | null;
  measuredCount: number | null;
  /** 그 물질이 **학습에 쓰였나.** 참조표 7,039건 중 5,631건만 학습셋이다. */
  inTrainingSet: boolean | null;
};

/** 모델 진단 · 학습셋 한 건에 대한 out-of-fold 결과. */
export type ErrorRow = {
  molId: string; smiles: string; inchikey: string;
  actual: string; predicted: string;
  probability: number;
  /** 임계값에서 떨어진 거리. 크게 틀린 것부터 보는 데 쓴다. */
  margin: number;
  labelConfidence: string; scaffold: string;
  measuredCount: number | null;
};

export type ErrorList = {
  cell: string; total: number; offset: number; items: ErrorRow[];
  threshold?: number; split?: string; nTotal?: number;
  counts?: Record<"TP" | "FP" | "FN" | "TN", number>;
  metrics?: { recall: number; precision: number; f1: number; mcc: number };
  fnConfidence?: Record<string, number>;
};

export type ErrorDetail = Omit<ErrorRow, "actual"> & {
  /** 학습 라벨이 없는 물질이면 null — 모르는 것을 음성으로 적지 않는다. */
  actual: string | null;
  cell: string; structureSvg: string; threshold: number;
  ad: AdResult; localXai: LocalXai | null; analogs: Analog[];
  /** 분석 원인 화면용 · 판정 결과 화면이 내는 것 전부. `full=1` 일 때만 온다. */
  full: Assessment | null;
};

export type Analog = {
  smiles: string; actual: string; predicted: string; hasPrediction: boolean;
  correct: boolean | null; correctKo: string; inTrainingSet: boolean;
  similarity: number; labelConfidence: string; reference: string;
  molId: string | null; name: string | null; cas: string | null;
  isSelf: boolean; svg: string;
};

export type Gauge = {
  label: string; value: number; min: number; max: number;
  pct: number; out_of_range: boolean;
};

export type Identity = {
  ok: boolean; cas: string | null; existingChemNo: string;
  chemicalName: string | null; formula: string | null; smiles: string;
  inchi: string | null; inchikey: string | null;
  otherRepresentation: string; stereoDescription: string | null;
  molWeight: number | null; nAtoms: number | null; nHeavyAtoms: number | null;
  nRings: number | null; pubchemCid: number | null;
  warnings: string[]; qprfSection1: Record<string, string>;
  structureSvg: string | null;
};

export type Assessment = {
  identity: Identity;
  overallLabel: string; overallProbability: number;
  grade: string | null; gradeDisplay: string;
  withheld: boolean; withheldReasons: string[]; action: string;
  tLow: number; tHigh: number;
  endpoints: EndpointPrediction[];
  nrEndpoints: EndpointPrediction[];
  lbdEndpoints: EndpointPrediction[];
  nActiveNr: number; pathwayPositive: boolean; lbdPositive: boolean;
  riskFlag: { name: string; description: string };
  /** 이 분자에서 SMARTS 로 찾은 작용기 · 전역 방향을 달고 온다 */
  groups?: XaiGroup[];
  /** **이 분자 하나**의 기여도 · 국소 TreeSHAP.
   *
   *  `groups` 와 축이 다르다. 저쪽 수치는 학습셋 전역 평균이고, 이쪽은
   *  이 분자를 모델에 넣었을 때 각 피처가 확률을 얼마나 움직였는지다.
   *  `base + total = probability` 가 성립한다. 적용범위 밖이면 없다. */
  localXai?: LocalXai | null;
  /** 이 물질에 대한 **규제기관의 결론**. 자료에 없으면 null —
   *  「없음」은 「음성」이 아니다. */
  regulatory?: RegulatorySources | null;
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
  overallModelName: string; qmrfId: string; isDummy: boolean;
  /** endpoint 7종만 미산출인가.
   *
   * `isDummy` 와 축이 다르다. `isDummy` 는 **전부** 가짜라는 뜻이고,
   * 이쪽은 종합 확률은 실제 모델이 냈지만 endpoint 별 모델이 아직 없어
   * 그 칸만 자리표시라는 뜻이다. */
  endpointsDummy?: boolean;
  charts?: {
    radar: string; scaleBar: string; miniHeatmap: string;
    adSpace: string;
    adDescriptors: string; adFragments: string;
    adSimilarity: string; adLeverage: string;
    distributions: Array<{ column: string; label: string; svg: string }>;
    gauges: Gauge[];
  };
};

/** 국소 기여도 한 건. 기여는 **양성 확률을 밀어 올린 양**이다. */
export type LocalXai = {
  method: string;
  /** 학습셋 평균 예측 · 모든 기여의 출발점 */
  base: number;
  probability: number;
  /** 기여의 총합 · `base + total = probability` */
  total: number;
  blocks: Array<{ block: string; contribution: number }>;
  descriptors: Array<{
    key: string; label: string; value: number; contribution: number;
  }>;
  /** 이 분자에서 **켜진** 비트만 · 기여 절댓값 내림차순 */
  substructures: Array<{
    kind: "MACCS" | "Morgan";
    bit: number;
    label: string;
    fragment: string;
    contribution: number;
  }>;
  narrative: string;
};

/** 외부 규제 자료 · **기관별**로 나뉜다.
 *
 *  둘 다 내용을 프로그램으로 받을 수 없다. ECHA 는 공개 API 가 없고
 *  EPA CompTox 는 API 키를 요구한다. 그래서 ECHA 는 받아 둔 목록을
 *  조회하고, EPA 는 식별자만 받아 링크를 정확히 건다. */
export type RegulatorySources = {
  /** 받아 둔 ECHA 평가 목록에서 찾은 건 · 없으면 null */
  echa: RegulatoryMatch | null;
  echaSearchUrl: string;
  /** EPA 가 문헌으로 본 이 물질의 ER·AR 활성 · 없으면 null */
  epa: EpaMatch | null;
  /** CompTox 물질 식별자 · 링크에 쓴다 */
  epaDtxsid: string | null;
  epaUrl: string;
  pubchemUrl: string;
};

/** EPA ER·AR 문헌 활성 한 건. */
export type EpaMatch = {
  agency: string;
  source: string;
  dtxsid: string | null;
  name: string | null;
  casrn: string | null;
  matchedBy: string | null;
  scores: Array<{
    /** er.binding · ar.agonist … */
    mode: string;
    label: string;
    /** Strong · Medium · Moderate · Weak · VeryWeak · Inactive */
    score: string;
    scoreKo: string;
    /** 측정된 어세이 수와 그중 활성 수. */
    tested?: number;
    activeCount?: number;
    active: boolean;
  }>;
  anyActive: boolean;
  /** 활성으로 나온 어세이 이름. */
  activeAssays?: string[];
  builtAt?: string | null;
};

export type RegulatoryMatch = {
  agency: string;
  source: string;
  asOf: string;
  substance: string | null;
  cas: string | null;
  ec: string | null;
  /** 어느 식별자로 찾았는가 · InChIKey 또는 CAS */
  matchedBy: string;
  /** 인체 건강 · 「양성」 「음성」, 결론 전이면 null */
  humanHealth: string | null;
  /** 원문 라벨 · ED_HH · not_ED · inconclusive */
  humanHealthLabel: string;
  /** 환경 영역 내분비계 교란 우려 */
  environment: boolean;
};

/** 보고서 요청 한 건 · 요청과 산출을 같은 줄에 담는다. */
export type ReportRequest = {
  /** 요청 행이 없으면 null — 아무도 요청하지 않은 판정이다. */
  id: number | null;
  analysisId: number;
  createdAt: string;
  /** 'customer' 고객이 요청 · 'consultant' 컨설턴트가 직접 · null 요청 없음 */
  origin: "customer" | "consultant" | null;
  requesterName: string | null;
  /** 고객이 고른 요청 항목 */
  note: string | null;
  inquiryId: number | null;
  /** 비어 있으면 **아직 안 만든 요청** */
  generatedAt: string | null;
  generatorName: string | null;
  generatedKind: "screening" | "qprf" | null;
  chemicalName: string | null;
  cas: string | null;
  smiles: string;
  grade: string | null;
  withheld: boolean;
};

export type AnalysisItem = {
  id: number; createdAt: string; inputValue: string; inputType: string;
  smiles: string; inchikey: string | null; cas: string | null; name: string | null;
  grade: string | null; withheld: boolean; probability: number | null;
  adWithin: boolean; riskFlag: string | null; nActiveNr: number | null;
  creditsUsed: number;
  payload: {
    endpoints?: Array<{
      endpoint: string; shorthand: string; label: string;
      probability: number; isLbd: boolean;
    }>;
    ad?: { failed?: string[]; reasons?: string[] };
    riskFlag?: [string, string];
  };
};

export type Summary = {
  total: number; creditsUsed: number; withheld: number;
  high: number; medium: number; low: number;
  first: string | null; last: string | null;
};

export type InquiryFile = {
  id: number; name: string; mime: string; bytes: number;
};

export type InquiryReply = {
  id: number; createdAt: string; author: string; isAdmin: boolean; body: string;
};

export type Inquiry = {
  id: number; createdAt: string; kind: string;
  subject: string; body: string; handled: boolean;
  files: InquiryFile[]; replies: InquiryReply[];
};

export type AdminInquiry = {
  id: number; createdAt: string; kind: string; email: string; name: string;
  org: string | null; subject: string; body: string; handled: boolean;
  member: boolean; files: InquiryFile[]; replies: InquiryReply[];
};

export type AdminUser = {
  id: number; email: string; name: string; org: string | null;
  credits: number; createdAt: string; role: "user" | "admin";
  analyses: number; lastAt: string | null;
};

export type AdminNotice = {
  kind: "inquiry" | "signup";
  refId: number; title: string; detail: string; at: string; href: string;
  read: boolean;
};

export type AdminOverview = {
  users: number; admins: number; analyses: number; withheld: number;
  creditsUsed: number; creditsLeft: number;
  inquiriesOpen: number; inquiriesAll: number;
  grades: Array<{ g: string; n: number }>;
  daily: Array<{ d: string; n: number }>;
  topUsers: Array<{
    id: number; email: string; name: string; org: string | null;
    credits: number; n: number;
  }>;
};

export type ModelInfo = {
  /** 학습을 마친 모델의 사양. 모델 파일이 없으면 `ready: false` 만 온다. */
  model?: {
    ready: boolean; reason?: string;
    model?: string; combo?: string; dim?: number; settings?: string;
    threshold?: number; thresholdBasis?: string;
    tLow?: number; tHigh?: number;
    /** 등급 칸의 건수와 구간 실측 양성률 · `core/predict.GRADE_BANDS`. */
    gradeBands?: Array<{
      grade: string; n: number; shareOfPositive: number | null;
      observedRate: number; test1: number;
    }>;
    trainedOn?: number; positives?: number; builtAt?: string;
    endpointsDummy?: boolean;
    /** endpoint 7종 모델의 사양. 7종이 **각자 다른 조합·설정·임계값**을
     *  쓰므로 Overall 처럼 한 줄로 요약할 수 없어 표로 온다.
     *  `core/predict_endpoints.status()` 가 만든다. */
    endpointModels?: {
      ready: boolean; reason?: string;
      builtAt?: string; bundle?: string;
      thresholdBasis?: string; preprocessing?: string;
      endpoints?: Array<{
        endpoint: string; model: string; combo: string; config: string;
        /** `Descriptor 18 · Flag 7 · Morgan 2,048` — 화면에 쓰는 말. */
        blocks: string;
        /** `D_CT + F + Mor_A` — 번들 블록 이름. 추적용. */
        blocksRaw?: string;
        dim: number; dimAfterVariance: number;
        threshold: number; trainedOn: number; positives: number;
        positiveRate: number; oofAuprc: number; oofAuroc: number;
        thresholdRecall: number;
        /** 운영 규칙 — 점수로 줄 세워 위에서 이 비율만큼 자른다. */
        topRatio?: number;
        /** 독립 Test 성능. 한 번만 열었다. */
        test?: Record<"test1" | "test2" | "merged", {
          n: number; positives: number;
          auprc: number; auprcLo: number; auprcHi: number; auroc: number;
          threshold: number; predPositive: number;
          tp: number; fp: number; fn: number; tn: number;
          recall: number; precision: number;
          topk?: { k: number; tp: number; fp: number; fn: number;
                   recall: number; precision: number };
        }>;
      }>;
      thresholdSingle?: string;
    };
    /** 모델이 **실제로 쓰는** 열. 후보 목록이 아니다. */
    features?: {
      descriptors?: string[];
      maccsUsed?: number;
      maccsExcluded?: number[];
      /** 쓰는 비트 전부 · 학습셋에서 자주 켜지는 순서. */
      maccsBits?: Array<{
        bit: number; label: string | null; smarts: string | null;
        nActive: number; ratio: number | null;
      }>;
      flags?: string[];
      morgan?: number;
      total?: number;
    };
  };
  /** 학습셋 OOF 성능 · `models/oof_errors.json` 을 그대로 받는다.
   *  화면에 수치를 적어 두지 않는다 — 모델을 바꾸면 그 파일만 다시
   *  만들면 화면이 따라오게 하려는 것이다. */
  oof?: {
    threshold?: number; split?: string; folds?: number; nTotal?: number;
    counts?: Record<"TP" | "FP" | "FN" | "TN", number>;
    metrics?: {
      recall?: number; precision?: number; f1?: number; mcc?: number;
      auprc?: number; prevalence?: number; auprcLift?: number;
    };
    generatedAt?: string;
  };
  preprocess: {
    steps?: Array<{
      step: string; n_in: number; n_excluded: number; reason: string; n_out: number;
    }>;
  };
  activeRatio: {
    endpoints?: Record<string, {
      n_active: number; n_measured: number;
      active_ratio: number | null; n_missing: number;
    }>;
  };
  adReference: {
    /** 적용범위 판정이 쓰는 기술자 열. 모델이 쓰는 것과 같아야 한다. */
    columns?: string[];
    similarity?: {
      threshold?: number; percentile_used?: number;
      threshold_if_all_basis?: number; n_unique_scaffolds?: number;
    };
    leverage?: {
      threshold?: number; p?: number; n?: number; train_exceed_ratio?: number;
    };
    euclidean?: { train_max_pairwise?: number; train_mean_pairwise?: number };
  };
  descriptorStats: {
    nMolecules: number; zeroVariance: string[];
    generatedAt: string | null; status: string | null;
  };
  fingerprintBits: { maccs_n_used?: number; morgan_n_used?: number };
  elementInventory: { n_elements?: number; n_isotope_labeled_molecules?: number };
  descriptors: Array<{ column: string; nameKo: string; unit: string; definition: string }>;
  limitations: string[];
};


/** 검토 대기함 · 우선순위 구분.
 *
 * **검토 순서를 정하는 운영 규칙**이지 규제 등급이 아니다. 두 축(위험 신호 ×
 * 적용범위)을 교차시켜 넷으로 가른다.
 */
export const BUCKETS = [
  "위험 · 적용범위 밖",
  "적용범위 밖",
  "위험 신호",
  "신호 없음",
] as const;
export type Bucket = (typeof BUCKETS)[number];

export type QueueItem = {
  id: number; createdAt: string; name: string | null; cas: string | null;
  smiles: string; grade: string | null; withheld: boolean;
  probability: number | null; adWithin: boolean; riskFlag: string | null;
  owner: string; org: string | null; bucket: Bucket;
};

export type QueueResult = {
  total: number; positive: number; outside: number; overlap: number;
  counts: Record<Bucket, number>;
  items: QueueItem[];
};


/** 전역 XAI · XAI 설계 **Level 1 (Technical XAI)**.
 *
 * 학습셋 Train 5,631 건의 TreeSHAP 결과다. **Test 를 읽지 않았다.** 성능이
 * 아니라 「이 모델이 무엇을 배웠나」에 대한 답이다. 키가 한글인 것은 모델
 * 쪽 산출물을 그대로 받기 때문이다 — 중간에서 이름을 바꾸지 않는다.
 */
export type GlobalXai = {
  생성: string;
  출처: string;
  방법: Record<string, string>;
  /** 모건 어휘 1,024비트가 학습셋의 (분자, 부분구조) 쌍 중 덮는 비율.
   *  나머지는 모델이 보지 않는 구조라 설명의 한계로 화면에 적는다.
   *  이전 모델 자료에는 없던 키라 optional 로 둔다. */
  대상건수?: number;
  모건어휘피복률?: number;
  모건부분구조수?: number;
  블록: Array<{
    블록: string; "피처 수": number; "평균 |기여| 합": number;
    "피처당 평균 |기여|": number; "일의 비중": number;
  }>;
  상위피처: Array<{
    피처: string; 블록: string; "평균 |기여|": number; "평균 기여": number;
  }>;
  부분구조: Array<{
    비트: number; "켜진 분자": number; "켜진 비율": number;
    "켜졌을 때 평균 기여": number; "꺼졌을 때 평균 기여": number;
    "평균 |기여|": number; 조각: string; 방향: string; 무엇인가: string;
  }>;
  /** `global_xai.json` 이 내는 이름 그대로다. 화면 표기는 「불순도」지만
   *  XGBoost 가 쓰는 이름이 gain 이라 키는 Gain 으로 남아 있다. */
  Gain대조: Array<{
    피처: string; 블록: string; "Gain 순위": number; "SHAP 순위": number;
    Gain: number; "SHAP 평균 |기여|": number;
  }>;
  작용기: XaiGroupGlobal[];
};

/** 작용기 묶음 (전역) · `global_xai.json` 의 모양 그대로다.
 *
 * 판정 결과에 실려 오는 `XaiGroup` 과 모양이 다르다. 이쪽은 **학습셋에서
 * 집계한 것**이고, 저쪽은 **이 분자에서 찾은 것**이다. 섞이면 「전역 방향」을
 * 「이 물질의 기여」로 읽는 사고가 난다. 그래서 타입을 따로 둔다.
 */
export type XaiGroupGlobal = {
  작용기: string;
  smarts: string;
  방향: string;
  최대기여: number;
  비트: Array<{ 비트: number; 조각: string; 일치율: number;
                "켜졌을 때 평균 기여": number }>;
};

/** 작용기 하나 · Level 3 (Chemical Interpretation) 의 어휘.
 *
 * `direction` 과 `globalMaxContribution` 은 **학습셋 전역 값**이다. 이
 * 물질의 SHAP 기여가 아니다 — 화면에 그렇게 적어야 한다.
 */
export type XaiGroup = {
  name: string;
  direction: string;
  nMatches: number;
  atoms: number[];
  globalMaxContribution: number | null;
  bits: Array<{ 비트: number; 조각: string; 일치율: number;
                "켜졌을 때 평균 기여": number }>;
};

/** 규제 대조 · 분석가 화면.
 *
 * ECHA 가 결론을 낸 물질에서 우리 모델이 반대로 답한 건을 모은다.
 * `agree` 가 null 이면 ECHA 가 아직 결론을 내지 않아 **대조할 수 없는**
 * 건이다. 일치/불일치 어느 쪽으로도 세지 않는다.
 */
export type Regulatory = {
  ready: boolean;
  reason?: string;
  source?: string;
  threshold?: number;
  total?: number;
  judged?: number;
  agree?: number;
  missed?: number;   // ECHA 양성 · 모델 음성
  over?: number;     // ECHA 음성 · 모델 양성
  pending?: number;
  skipped?: number;
  items?: RegulatoryItem[];
};

export type RegulatoryItem = {
  substance: string | null;
  cas: string | null;
  echaLabel: string | null;
  echa: string | null;
  model: string;
  probability: number;
  grade: string;
  smiles: string;
  agree: boolean | null;
};

/* ─────────────────────────────────────── 외부자료 연계 ─── */

/** 연계 상태 · 모델 서비스 `external.status()` 그대로다. */
export type ExternalStatus = {
  ctx: { base: string; hasKey: boolean; keyMasked: string };
  echa: {
    exists: boolean; rows: number; sizeKb?: number; updatedAt?: string;
    byLabel?: Record<string, number>; envED?: number; withStructure?: number;
  };
  epa: {
    exists: boolean; rows: number; sizeKb?: number; updatedAt?: string;
    source?: string | null;
    /** 참조표를 만든 시각. CTX API 로 받아 온 것에만 있다. */
    builtAt?: string | null;
    /** 그때 받은 어세이. names 는 앞 40개까지만 온다. */
    assays?: { total?: number; er?: number; ar?: number; names?: string[] };
  };
  backups: string[];
  columns: { filled: string[]; derived: string[] };
  labels: Record<string, string>;
};

/** 키 점검 결과. 실제로 한 번 조회해 본 값이다. */
export type CtxCheck = { ok: boolean; message: string };

/** 등록 보고서 · 몇 줄을 읽고 무엇을 찾았는지. */
export type EchaIngest = {
  rows: number;
  structureFound: number;
  structureMissing: number;
  missingNames: string[];
  tox21Matched: number;
  byLabel: Record<string, number>;
  backup: string | null;
  usedCtx: boolean;
};
