/** 공용 표시 요소 · 카드 · 배지 · 테이블 · SVG · 푸터
 *
 * SVG는 모델 서비스가 만들어 문자열로 준다. 우리 서버가 생성한 값이므로
 * dangerouslySetInnerHTML로 삽입한다. 사용자 입력이 그대로 들어오는
 * 경로가 아니다.
 */
import Link from "next/link";
import type { AdResult, Analog, Gauge, XaiGroup } from "@/lib/types";

/* ---------------------------------------------------------------- 텍스트 */
/** 화면 머리.
 *
 * 꼬리표(작은 대문자) → 큰 제목 → 설명 순으로 둔다. 12px 과 clamp(25→38px)
 * 를 한 덩어리에 둬서 **크기 대비**를 만든다. 아래에 선을 하나 그어 본문과
 * 끊는다 — 랜딩의 무대형 구성을 업무 화면에서 쓸 수 있게 압축한 형태다.
 */
export function PageTitle({
  title, sub, eyebrow,
}: { title: string; sub?: string; eyebrow?: string }) {
  // 눈썹문구가 제목과 같으면 같은 말을 두 번 보여 주게 된다. 로그아웃
  // 상태의 여러 화면이 그렇게 호출하고 있어 호출부마다 고치는 대신
  // 여기서 한 번 막는다.
  const brow = eyebrow && eyebrow !== title ? eyebrow : null;
  return (
    <header className="phead">
      {brow ? <span className="t-eyebrow">{brow}</span> : null}
      <h1 className="t-h2">{title}</h1>
      {sub ? <p className="phead__sub">{sub}</p> : null}
    </header>
  );
}

/** 섹션 머리 · 꼬리표 + 제목. 옛 색 띠를 버렸다. */
export function Section({ label, hint }: { label: string; hint?: string }) {
  return (
    <div className="sec">
      <h3 className="t-h4">{label}</h3>
      {hint ? <span className="clip">{hint}</span> : null}
    </div>
  );
}

/** 접히는 섹션 · `Section` 자리에 그대로 들어간다.
 *
 *  `group` 을 주면 `<details name>` 아코디언이 되어 한 번에 하나만 열린다.
 *  판정 결과처럼 **각각 따로 펼치는** 화면에서는 주지 않는다.
 */
export function Fold({
  label, hint, children, group, open,
}: {
  label: string;
  hint?: string;
  children: React.ReactNode;
  group?: string;
  open?: boolean;
}) {
  return (
    <details className="fold" name={group} open={open}>
      <summary>
        {label}
        {hint ? <span className="clip">{hint}</span> : null}
      </summary>
      <div className="fold__b">{children}</div>
    </details>
  );
}

export function Note(
  { children, className }: { children: React.ReactNode; className?: string },
) {
  return <p className={className ? `note ${className}` : "note"}>{children}</p>;
}

/** 큰 숫자 줄.
 *
 * 처음에 near-black 띠로 만들었다가 되돌렸다 — 참고한 사이트에서 검은 면은
 * **푸터 하나뿐**이고 본문 섹션은 전부 흰색이다. 넓은 검정은 업무 화면에서
 * 눈이 피로하다.
 *
 * 대비는 색이 아니라 **크기와 선**으로 만든다. 꼬리표 12px ↔ 숫자
 * clamp(34→72px), 칸 사이는 세로선 하나.
 */
export function Figures({
  items,
}: { items: Array<{ t: string; v: string; n?: string; vClass?: string }> }) {
  return (
    <section className="figs">
      {items.map((f) => (
        <div key={f.t} className="fig">
          <span className="fig__k">{f.t}</span>
          <div className={f.vClass ? `fig__v ${f.vClass}` : "fig__v"}>{f.v}</div>
          {f.n ? <p className="fig__n">{f.n}</p> : null}
        </div>
      ))}
    </section>
  );
}

/* ---------------------------------------------------------------- 카드 */
export function Cards({
  items, accent,
}: {
  /** `k` 가 있으면 **그 카드**를 강조한다. 없으면 첫 카드에 `accent` 를
   *  입힌다 — 판정 결과에서는 결론이 세 번째 칸에 있어 자리로 정할 수 없다.
   *  `vc` 는 테두리·바탕은 두고 **값 글자만** 그 색으로 적는다. */
  items: Array<{ t: string; v: string; n?: string; k?: string | null; vc?: string | null }>;
  accent?: string | null;
}) {
  const color: Record<string, [string, string]> = {
    // 결론 · 화면에서 가장 먼저 읽혀야 하는 값이다.
    Active: ["var(--high)", "var(--high-bg)"],
    Inactive: ["var(--low)", "var(--low-bg)"],
    // 검토 등급 · 고객 화면과 판정 보류에서 쓴다.
    High: ["var(--high)", "var(--high-bg)"],
    Medium: ["var(--med)", "var(--med-bg)"],
    Low: ["var(--low)", "var(--low-bg)"],
    "판정 보류": ["var(--hold)", "var(--hold-bg)"],
  };
  const keyed = items.some((it) => it.k);
  return (
    <div className="cards">
      {items.map((it, i) => {
        const key = keyed ? it.k : i === 0 ? accent : null;
        const hit = key ? color[key] : undefined;
        const vcol = hit ? hit[0] : it.vc ? color[it.vc]?.[0] : undefined;
        return (
          <div
            key={it.t}
            className="kc"
            style={hit ? { borderColor: hit[0], background: hit[1] } : undefined}
          >
            <p className="t">{it.t}</p>
            <p className={it.v.length > 7 ? "v sm" : "v"}
               style={vcol ? { color: vcol } : undefined}>{it.v}</p>
            <p className="n">{it.n ?? ""}</p>
          </div>
        );
      })}
    </div>
  );
}

/* ---------------------------------------------------------------- 배지 */
export function Badge({ label, muted }: { label: string | null; muted?: boolean }) {
  if (muted || !label || label === "No Information") {
    return <span className="bdg b-na">{label ?? "—"}</span>;
  }
  const cls = label === "Active" ? "b-act" : label === "Inactive" ? "b-ina" : "b-na";
  return <span className={"bdg " + cls}>{label}</span>;
}

/** 등급 배지.
 *
 * CSS 는 `.b-high` · `.b-med` · `.b-low` 로 소문자다. 여기서 등급 문자열을
 * 그대로 붙이면 `b-High` 가 되어 **어떤 색 규칙에도 걸리지 않는다.** 한동안
 * 등급 배지가 무채색으로 나오던 원인이라 표를 두고 변환한다.
 */
const GRADE_CLASS: Record<string, string> = {
  High: "b-high", Medium: "b-med", Low: "b-low",
};

export function GradeBadge({
  grade, withheld,
}: { grade: string | null; withheld?: boolean }) {
  if (withheld) return <span className="bdg bdg-g b-hold">판정 보류</span>;
  // 등급은 양성에만 붙는다. 비어 있으면 음성이다 — 「—」로 두면
  // 값을 못 읽은 것처럼 보여 그 사실을 적는다.
  if (!grade) return <span className="bdg bdg-g b-na">음성</span>;
  return (
    <span className={`bdg bdg-g ${GRADE_CLASS[grade] ?? "b-na"}`}>{grade}</span>
  );
}

/* ---------------------------------------------------------------- SVG */
export function Svg({ html, className }: { html: string; className?: string }) {
  return (
    <div
      className={className ?? "svgbox"}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}

export function Structure({ svg, caption }: { svg: string | null; caption?: string }) {
  if (!svg) return null;
  return (
    <div>
      <div className="struct" dangerouslySetInnerHTML={{ __html: svg }} />
      {caption ? (
        <p className="note" style={{ textAlign: "center" }}>{caption}</p>
      ) : null}
    </div>
  );
}

/* ---------------------------------------------------------------- 게이지 */
export function Gauges({ items }: { items: Gauge[] }) {
  return (
    <>
      {items.map((g) => (
        <div className="gw" key={g.label}>
          <div className="gl">
            {g.label} · <b>{g.value.toLocaleString()}</b>{" "}
            <span style={{ color: "#9ba5b7" }}>
              (학습셋 {g.min.toLocaleString()} ~ {g.max.toLocaleString()})
            </span>
            {g.out_of_range ? (
              <span style={{ color: "var(--hold)", fontWeight: 700 }}> 범위 초과</span>
            ) : null}
          </div>
          <div className="gb">
            <i className={g.out_of_range ? "oor" : ""} style={{ left: g.pct + "%" }} />
          </div>
          <div className="gs">
            <span>{g.min.toLocaleString()}</span>
            <span>{g.max.toLocaleString()}</span>
          </div>
        </div>
      ))}
    </>
  );
}

/* ---------------------------------------------------------------- Risk Flag */
export function RiskMatrix({
  pathway, lbd,
}: { pathway: boolean; lbd: boolean }) {
  const cell = (on: boolean, name: string, desc: string) => (
    <td className={on ? "on" : ""}>
      <b>{name}</b>
      <i>{desc}</i>
    </td>
  );
  return (
    <table className="mtx">
      <thead>
        <tr>
          <th style={{ width: "27%" }} />
          <th>LBD 결합 양성</th>
          <th>LBD 결합 음성</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>Pathway 반응 양성</th>
          {cell(pathway && lbd, "High Risk", "두 신호 모두 확인")}
          {cell(pathway && !lbd, "추가 검토", "비수용체 경로 가능성")}
        </tr>
        <tr>
          <th>Pathway 반응 음성</th>
          {cell(!pathway && lbd, "Caution", "조건부 활성화 가능성")}
          {cell(!pathway && !lbd, "낮은 주의", "두 신호 모두 음성")}
        </tr>
      </tbody>
    </table>
  );
}

/* ---------------------------------------------------------------- 유사물질 */
/** 유사 구조 물질 한 건.
 *
 * 고객에게 접는 것 (`deep=false`)
 *   Tanimoto 유사도 · 모델 예측(OOF) · Label Confidence · Used in Model ·
 *   Reference · SMILES. 고객이 쓸 말이 아니고, 특히 「모델 예측 (OOF)
 *   미산출」은 **빈 칸을 보여 주는 것**이다. 남기는 것은 구조 그림 · 이름 ·
 *   실측 결과뿐이다 — 「닮은 물질이 실제 실험에서 어땠나」가 고객이 이
 *   카드에서 가져갈 전부다.
 */
export function AnalogCard({ g, index, deep = true }: {
  g: Analog; index: number; deep?: boolean;
}) {
  const pair = (k: string, v: React.ReactNode) => (
    <div className="pair">
      <div className="k">{k}</div>
      <div className="v">{v}</div>
    </div>
  );

  return (
    <div className="anlg">
      <div className="img" dangerouslySetInnerHTML={{ __html: g.svg }} />
      <div className="body">
        <div className="ttl">
          {index}. {g.name ?? g.molId ?? "유사물질"}
          {g.isSelf ? (
            <span style={{ color: "#9ba5b7", fontWeight: 400 }}> · 입력 물질 자신</span>
          ) : null}
        </div>
        {deep ? (
          <>
            {/* 네 칸을 뺐다. `Used in Model` 과 `Reference` 는 유사물질을
                학습셋 안에서만 찾고 출처도 Tox21 하나여서 어느 물질에나
                같은 값이다. `모델 예측 (OOF)` 은 참조표에 out-of-fold 예측
                열이 없어 전부 미산출로 나온다. `Label Confidence` 는 값이
                변하지만 이름만으로 뜻이 읽히지 않아 같이 내렸다. */}
            <div className="grid">
              <div>
                {pair("Tanimoto 유사도", <b>{g.similarity.toFixed(3)}</b>)}
              </div>
              <div>
                {pair("실측 (Actual)", <Badge label={g.actual} />)}
              </div>
            </div>
            <div className="mono" style={{ marginTop: 6 }}>{g.smiles}</div>
          </>
        ) : (
          <div className="grid">
            <div>{pair("실제 실험 결과", <Badge label={g.actual} />)}</div>
          </div>
        )}
      </div>
    </div>
  );
}

/* ------------------------------------------------------ 국소 기여도 */
/** 이 분자 하나의 기여도.
 *
 *  막대 하나가 피처 하나다. 길이는 **가장 큰 기여를 1 로 본 상대값**이고,
 *  오른쪽(붉은색)이 양성 쪽, 왼쪽(초록색)이 음성 쪽이다. 절댓값을 숫자로도
 *  같이 적는다 — 막대만으로는 0.04 와 0.004 를 구별할 수 없다.
 */
export function ContribRows({ items, scale }: {
  /** `aside` 는 설명 바로 옆에 붙는 것 — 지금은 MACCS 의 「구조」 버튼이다.
   *  막대 끝에 두면 어느 줄의 버튼인지 눈이 한 번 되돌아가야 해서,
   *  가리키는 이름 옆에 붙였다. 없는 줄은 그냥 비워 둔다. */
  items: Array<{
    key: string; head: React.ReactNode; sub?: string; c: number;
    aside?: React.ReactNode;
  }>;
  /** 길이를 맞출 기준값. **나란히 놓는 표끼리는 반드시 같은 값을 준다** —
   *  각자 자기 최대값으로 그리면 6배 차이 나는 값이 같은 길이가 된다. */
  scale?: number;
}) {
  const max = scale ?? Math.max(...items.map((x) => Math.abs(x.c)), 1e-9);
  return (
    <div className="cbars">
      {items.map((x) => (
        <div className="cbar" key={x.key}>
          <div className="cbar__t">
            <div className="cbar__h"><b>{x.head}</b>{x.aside}</div>
            {x.sub ? <i>{x.sub}</i> : null}
          </div>
          <div className="cbar__track">
            <span
              className={x.c >= 0 ? "cbar__f up" : "cbar__f dn"}
              style={{ width: `${(Math.abs(x.c) / max) * 50}%` }}
            />
          </div>
          <div className={"cbar__n " + (x.c >= 0 ? "up" : "dn")}>
            {x.c >= 0 ? "+" : "−"}{Math.abs(x.c).toFixed(4)}
          </div>
        </div>
      ))}
    </div>
  );
}

/* ---------------------------------------------------------------- 알림 */
export function DummyBanner() {
  return (
    <div className="dummy">
      ※ 더미 모델 · 예측 확률과 성능 지표는 실제 값이 아닙니다.
      적용범위 판정과 유사물질은 학습 자료로 실제 계산한 값입니다.
    </div>
  );
}

/** 화면 맨 아래 고지.
 *
 * 바로 위 버튼·본문과 붙으면 그 흐름의 일부로 읽힌다. 독립된 고지이므로
 * 위쪽 여백을 넉넉히 띄워 끊는다.
 */
export function Disclaimer() {
  return (
    <div className="warn disclaimer">
      본 도구는 분자 구조로부터 내분비계 교란 가능성을 예측해 검토 우선순위를
      제시하는 <b>스크리닝 보조 도구</b>입니다. REACH는 동물실험을 줄이기 위해
      (Q)SAR을 포함한 대체 방법을 시험자료 보완 수단으로 인정하며, 본 도구의
      예측도 그 범위에서 활용합니다. 규제 판정을 완전히 대체하지는 않으며,
      최종 판단은 전문가 검토를 거쳐야 합니다.
    </div>
  );
}

/* ---------------------------------------------------------------- 푸터 */
export function Footer() {
  return (
    <footer className="foot">
      <div className="container">
        <div className="cols">
          <div className="c">
            <b>EDC Screening</b>
            <div>
              Tox21 기반 QSAR 스크리닝<br />
              OECD QSAR 5원칙 대응<br />
              QMRF · QPRF 양식 산출
            </div>
          </div>
          <div className="c">
            <b>산출물</b>
            <div>
              Screening Report · 물질 단위<br />
              QPRF · 예측 단위 (켐토피아 양식)<br />
              QMRF · 모델 문서
            </div>
          </div>
          <div className="c">
            <b>데이터 출처</b>
            <div>
              Tox21 (NIH · EPA · FDA · NCATS)<br />
              PubChem BioAssay<br />
              구조 조회 · PubChem PUG REST
            </div>
          </div>
          <div className="c">
            <b>고지</b>
            <div>
              본 도구는 스크리닝 보조 도구이며<br />
              규제 판정을 대체하지 않습니다.<br />
              최종 판단은 전문가 검토가 필요합니다.
            </div>
          </div>
          <div className="c">
            <b>문의</b>
            <div>
              <Link href="/contact">문의하기</Link><br />
              도입 · 기술 · 보고서 문의<br />
              오류 신고
            </div>
          </div>
        </div>
        <div className="bottom">
          MSBA Capstone · 켐토피아 협력 과제 · 박선하 · 윤민경
        </div>
      </div>
    </footer>
  );
}

/** 고객용 설명 · **검증된 수치만 읽어 조합한 규칙 기반 문장**
 *
 * 왜 필요한가
 *   고객 화면에서 QPRF 3.4 문장을 그대로 보여 주고 있었다. 「검증셋 Recall은
 *   0.86, AUPRC는 0.71이다(Scaffold Split 기준)」 같은 문장이다. 규제 문서에는
 *   들어가야 하지만, 도구를 직접 써 보러 온 사람에게 할 말이 아니다.
 *   어려운 것을 빼기만 하고 쉬운 것을 넣지 않은 상태였다.
 *
 * 무엇을 쓰지 않나
 *   확률·임계값·AUPRC 같은 내부 수치를 쓰지 않는다. **없는 기전을 지어내지
 *   않는다** — 모델이 계산한 값과 학습 데이터의 실측 라벨만 말로 바꾼다.
 *   LLM 을 부르지 않는다. 같은 입력이면 같은 문장이 나온다.
 *
 * 무엇을 말하나
 *   ① 결론  ② 왜 그렇게 보았나(닮은 물질의 실측값)  ③ 얼마나 믿을 수 있나
 *   ④ 다음에 할 일
 */
export function CustomerExplain({
  grade, withheld, adWithin, analogs, riskFlagConsistent, name,
}: {
  grade: string | null;
  withheld: boolean;
  adWithin: boolean;
  analogs: Analog[];
  riskFlagConsistent: boolean;
  name: string;
}) {
  // 자기 자신은 근거에서 뺀다 — 학습셋에 있는 물질이면 1위가 자신이 된다
  const others = analogs.filter((a) => !a.isSelf);
  const active = others.filter((a) => a.actual === "Active").length;
  const top = others[0];

  const 결론 = withheld
    ? `${name}은(는) 모델이 판단을 보류한 물질입니다.`
    : grade === "High"
      ? `${name}은(는) 추가 검토가 필요한 물질로 나왔습니다.`
      : grade === "Medium"
        ? `${name}은(는) 한 번 확인해 보시기를 권합니다.`
        : `${name}은(는) 지금 단계에서 우선 검토 대상은 아닙니다.`;

  const 근거 = others.length
    ? `구조가 닮은 물질 ${others.length}건을 학습 데이터에서 찾았고, ` +
      (active
        ? `그중 ${active}건이 실제 실험에서 내분비계 반응을 보였습니다.`
        : "그중 실제 실험에서 내분비계 반응을 보인 것은 없었습니다.") +
      (top ? ` 가장 닮은 것은 ${top.name ?? top.molId ?? "이름이 없는 물질"}입니다.` : "")
    : "구조가 닮은 물질을 학습 데이터에서 찾지 못했습니다.";

  const 신뢰 = adWithin
    ? "이 물질은 모델이 학습한 구조들과 비슷한 범위에 있어, 판단에 쓸 근거가 있습니다."
    : "이 물질은 모델이 학습한 구조들과 많이 달라, 모델의 판단을 그대로 믿기 어렵습니다.";

  const 불일치 = !riskFlagConsistent
    ? " 다만 두 가지 신호가 서로 어긋나, 전문가 확인이 필요한 경우입니다."
    : "";

  const 다음 = withheld || !adWithin
    ? "켐토피아 컨설턴트의 수동 검토를 요청하시는 것이 좋습니다."
    : grade === "High"
      ? "문헌·시험 자료를 확인하거나, 켐토피아에 정밀검토를 요청하실 수 있습니다."
      : grade === "Medium"
        ? "기존에 가지고 계신 자료와 공개 데이터베이스를 먼저 확인해 보십시오."
        : "검토했다는 기록으로 남겨 두시면 됩니다.";

  // 짧게 둔다. 고객이 읽는 자리라 문단이 늘어나면 결론이 묻힌다.
  // 근거와 신뢰도는 **한 문단으로 붙이고**, 한계 고지는 화면 맨 아래
  // `Disclaimer` 가 이미 말하므로 여기서 되풀이하지 않는다.
  return (
    <div className="explain">
      <p className="explain__lead">{결론}</p>
      <p>{근거} {신뢰}{불일치}</p>
      <p className="explain__next"><b>다음에 하실 일</b> · {다음}</p>
    </div>
  );
}


/* ------------------------------------------------------- 구조 신호 (Layer 3) */
/** 구조 신호 · XAI 설계의 **Layer 3 (Chemical Interpretation)**.
 *
 * 무엇을 하나
 *   모델이 쓰는 지문 비트는 사람이 읽을 수 없다 — `cccc(c)O` 를 고객에게
 *   보여 줄 수 없다. 그래서 학습셋 전역 SHAP 에서 **작용기 이름이 붙은
 *   비트들**을 작용기 단위로 모아 두고, 이 분자에서 같은 작용기를 SMARTS 로
 *   직접 찾아 보여 준다.
 *
 * 무엇이 **아닌가** — 이 구분이 이 컴포넌트의 핵심이다
 *   여기 나오는 기여 숫자는 **학습셋 전역 값**이다. 「이 물질에서 이 작용기가
 *   확률을 얼마나 올렸다」는 국소 SHAP 이 아니다. 둘을 섞으면 근거를 과장하는
 *   사고가 난다. 그래서 화면에 「전역」이라고 적고, 국소 기여는 모델을 앱에
 *   연결한 뒤에 따로 낸다.
 *
 * 사실과 해석의 경계
 *   「이 분자에 페놀이 있다」는 되짚기가 필요 없는 **사실**이다 (SMARTS 일치).
 *   「페놀은 양성 쪽 신호다」는 학습셋에서 관측한 **경향**이다. 두 문장을
 *   따로 적는다.
 */
export function StructureSignals({ groups, deep, coverage }: {
  groups: XaiGroup[];
  deep: boolean;
  /** 모건 어휘 피복률 · `global_xai.json` 의 값을 넘긴다. 수치를 여기
   *  적어 두면 모델을 바꿔도 안 따라오므로 받지 못하면 숫자를 뺀다. */
  coverage?: number;
}) {
  if (!groups.length) {
    return (
      <div className="info">
        {deep
          ? "학습셋 전역 SHAP 에서 이름이 붙은 작용기 가운데 이 분자에 해당하는 것이 없습니다. "
            + (coverage != null
               ? `모델의 모건 어휘 피복률은 ${(coverage * 100).toFixed(1)}% 이므로, `
               : "모델의 모건 어휘가 모든 부분구조를 담고 있지는 않으므로, ")
            + "이름 붙지 않은 부분구조로 판정했을 수 있습니다."
          : "이 물질에서는 저희가 이름을 붙여 둔 구조 특징이 확인되지 않았습니다. 판정은 분자 전체의 성질을 함께 보고 내린 결과입니다."}
      </div>
    );
  }

  const pos = groups.filter((g) => g.direction === "양성 쪽");

  if (!deep) {
    // 고객 · 숫자도 비트도 내지 않는다. 이름과 방향만 평문으로.
    return (
      <>
        <p className="t-body">
          이 물질에는 <b>{names(groups)}</b> 구조가 들어 있습니다.
          {pos.length ? (
            <> 이 가운데 <b>{names(pos)}</b>{particle(names(pos))} 학습
              자료에서 내분비계 교란 활성과 함께 자주 관찰된 구조입니다.</>
          ) : null}
        </p>
        <Note>
          구조가 있다는 것은 <b>확인된 사실</b>이고, 그 구조가 활성과 관련
          있다는 것은 <b>학습 자료에서 관찰된 경향</b>입니다. 이 물질이 실제로
          유해하다는 뜻이 아닙니다.
        </Note>
      </>
    );
  }

  // 분석가·컨설턴트 · 전역 기여와 비트까지 짚는다
  return (
    <>
      <table className="rt">
        <thead>
          <tr>
            <th style={{ width: "16%" }}>작용기</th>
            <th style={{ width: "9%" }}>전역 방향</th>
            <th className="num" style={{ width: "11%" }}>분자 내 일치</th>
            <th className="num" style={{ width: "13%" }}>전역 최대 기여</th>
            <th>기여 비트 (조각 · 일치율)</th>
          </tr>
        </thead>
        <tbody>
          {groups.map((g) => (
            <tr key={g.name}>
              <td><b>{g.name}</b></td>
              <td>
                <span className={"bdg " + (g.direction === "양성 쪽" ? "b-high" : "b-low")}>
                  {g.direction.replace(" 쪽", "")}
                </span>
              </td>
              <td className="num">{g.nMatches}곳</td>
              <td className="num">
                {g.globalMaxContribution == null
                  ? "—" : g.globalMaxContribution.toFixed(4)}
              </td>
              <td className="mono mono-1">
                {g.bits.slice(0, 3).map((b) => `${b.비트}·${b.조각}(${b.일치율}%)`)
                  .join("  ")}
                {g.bits.length > 3 ? `  +${g.bits.length - 3}` : ""}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="warn">
        <b>전역 기여입니다 — 이 물질의 국소 SHAP 이 아닙니다.</b> 「전역 최대
        기여」는 학습셋 전체에서 그 작용기가 붙은 비트가 켜졌을 때의 평균
        기여 중 가장 큰 값입니다. 이 분자에서 그만큼 기여했다는 뜻이 아닙니다.
        「분자 내 일치」만이 이 물질에 대한 사실입니다 (SMARTS 일치 횟수).
      </div>
      <Note>
        작용기 정의와 전역 수치의 출처는{" "}
        <Link href="/xai" className="linkish">피처 기여도</Link> 화면에
        있습니다.
      </Note>
    </>
  );
}

/** 작용기 이름을 가운뎃점으로 잇는다. */
function names(gs: XaiGroup[]): string {
  return gs.map((g) => g.name).join(" · ");
}

/** 「은 / 는」을 받침으로 고른다.
 *
 * 작용기 이름이 자료에서 오므로 문장을 손으로 쓸 수 없다. 「아릴 포스페이트은」
 * 처럼 틀린 조사가 고객 화면에 나가지 않게 한글 마지막 글자의 종성을 본다.
 * 한글이 아닌 글자로 끝나면(영문 약어 등) 안전한 쪽으로 「는」을 쓴다.
 */
function particle(word: string): string {
  const ch = word.trim().slice(-1);
  const code = ch.charCodeAt(0);
  if (code < 0xac00 || code > 0xd7a3) return "는";
  return (code - 0xac00) % 28 === 0 ? "는" : "은";
}

/* ---------------------------------------------------------------- 적용범위 */
/** 적용범위 판정 · 네 칸으로 나눠 **네 관문을 한눈에** 보여 준다.
 *
 * 규칙이 AND 라 네 가지를 **모두** 통과해야 적용범위 안이다. 그래서
 * 하나씩 줄 세우기보다 같은 크기의 네 칸으로 늘어놓는 편이 규칙 모양과
 * 맞는다. 어느 칸이 빨간지 보면 그게 탈락 사유다.
 *
 * 칸마다 몸통 그림이 다른 이유
 *   유사도·Leverage 는 **연속값**이라 기준선에서 얼마나 떨어졌는지를
 *   막대로 잴 수 있다. 분자기술자·구조 단편은 **개수**라 축이 없다.
 *   개수에 축을 씌우면 없는 눈금을 지어내는 셈이라, 칸을 센 그대로
 *   늘어놓는 단위 그림으로 그린다.
 *
 * 합산 점수는 만들지 않는다. 평균을 내면 「셋은 좋은데 하나가 탈락」이
 * 가려지는데, 그 하나가 판정을 뒤집는 쪽이다.
 */
export function AdGrid({ ad }: { ad: AdResult }) {
  const simPass = ad.maxSimilarity >= ad.similarityThreshold;
  const levPass = ad.leverage != null && ad.leverageThreshold != null
    ? ad.leverage <= ad.leverageThreshold
    : true;
  const nOor = ad.outOfRange.length;
  const nNovel = ad.novelBits.length;

  return (
    <div className="adq">
      <Quad title="구조 유사도" sub="가장 닮은 학습 물질과의 Tanimoto 거리"
            pass={simPass}>
        <Big v={ad.maxSimilarity.toFixed(3)}
             n={`기준 ${ad.similarityThreshold.toFixed(3)} 이상`} />
        <Track value={ad.maxSimilarity} thr={ad.similarityThreshold}
               max={1} inside="right" pass={simPass}
               lo="0 · 전혀 다름" hi="1 · 같은 구조" />
      </Quad>

      <Quad title="Leverage" sub="학습 분포 중심에서의 거리"
            pass={levPass}>
        {ad.leverage != null && ad.leverageThreshold != null ? (
          <>
            <Big v={ad.leverage.toFixed(5)}
                 n={`기준 ${ad.leverageThreshold.toFixed(5)} 이하`} />
            <Track value={ad.leverage} thr={ad.leverageThreshold}
                   // 축 끝은 기준의 두 배. 벗어난 물질이 잘리지 않게 넓힌다.
                   max={Math.max(ad.leverageThreshold * 2, ad.leverage * 1.15)}
                   inside="left" pass={levPass}
                   lo="0 · 한가운데" hi="가장자리" />
          </>
        ) : <Big v="—" n="계산하지 않음" />}
      </Quad>

      <Quad title="분자기술자 영역" sub="12개 값의 학습 자료 범위 포함 여부"
            pass={nOor === 0}>
        <Big v={`${12 - nOor} / 12`} n={nOor ? `${nOor}개 범위 밖` : "전부 범위 내"} />
        <Units total={12} bad={nOor} />
        {nOor ? <p className="adq__x">{ad.outOfRange.join(", ")}</p> : null}
      </Quad>

      <Quad title="구조 단편 영역" sub="구조 조각의 학습 자료 포함 여부"
            pass={nNovel === 0}>
        <Big v={`${ad.nFragments - nNovel} / ${ad.nFragments}`}
             n={nNovel ? `새 조각 ${nNovel}개` : "전부 학습 자료에 있음"} />
        <Units total={ad.nFragments} bad={nNovel} />
        {nNovel ? (
          <p className="adq__x">MACCS {ad.novelBits.slice(0, 8).join(", ")}</p>
        ) : null}
      </Quad>
    </div>
  );
}

function Quad(
  { title, sub, pass, children }: {
    title: string; sub: string; pass: boolean; children: React.ReactNode;
  },
) {
  return (
    <section className={"adq__c" + (pass ? "" : " bad")}>
      <header>
        <b>{title}</b>
        {/* `ok` 는 경고 상자(.ok)가 이미 쓰고 있다. 같이 걸면 배지가
            그 상자 모양을 물려받는다. */}
        <span className={"adq__v " + (pass ? "adq__v--ok" : "adq__v--no")}>
          {pass ? "통과" : "탈락"}
        </span>
      </header>
      <p className="adq__s">{sub}</p>
      {children}
    </section>
  );
}

/** 칸의 결론 숫자. 네 칸의 눈이 같은 높이에 오도록 모양을 맞춘다. */
function Big({ v, n }: { v: string; n: string }) {
  return (
    <p className="adq__b">
      <b>{v}</b>
      <i>{n}</i>
    </p>
  );
}

/** 연속값 막대 · 기준선 한 줄과 이 물질의 자리.
 *  `inside` 는 통과 구간이 어느 쪽인가 — 유사도는 클수록, Leverage 는
 *  작을수록 안전해서 방향이 반대다. */
function Track(
  { value, thr, max, inside, pass, lo, hi }: {
    value: number; thr: number; max: number;
    inside: "left" | "right"; pass: boolean; lo: string; hi: string;
  },
) {
  const pct = (n: number) => Math.max(0, Math.min(100, (n / max) * 100));
  const t = pct(thr);
  return (
    <>
      <div className="adq__t">
        <span className="zone"
              style={inside === "right"
                ? { left: t + "%", right: 0 }
                : { left: 0, width: t + "%" }} />
        <span className="thr" style={{ left: t + "%" }} />
        {/* 막대가 끝을 잘라 내므로 마커를 제 폭만큼 안으로 당긴다 */}
        <i className={pass ? "" : "no"}
           style={{ left: `calc(${pct(value)}% - ${(pct(value) / 100) * 3}px)` }} />
      </div>
      <div className="adq__e"><span>{lo}</span><span>{hi}</span></div>
    </>
  );
}

/** 개수 그림 · 센 만큼 칸을 늘어놓고 문제 있는 수만큼 빨갛게 둔다.
 *  칸의 **자리**에는 뜻이 없다 — 세는 그림이지 지도가 아니다. */
function Units({ total, bad }: { total: number; bad: number }) {
  const n = Math.max(0, total);
  return (
    <div className="adq__u" aria-label={`${n}칸 중 ${bad}칸 벗어남`}>
      {Array.from({ length: n }, (_, i) => (
        <span key={i} className={i < n - bad ? "" : "no"} />
      ))}
    </div>
  );
}
