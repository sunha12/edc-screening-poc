"use client";

/** 모델 정보 · QMRF 요약 · 학습 데이터 · 적용범위 기준 · 한계
 *
 * QMRF는 모델 1개당 1개인 문서다. 물질과 무관하며 모든 QPRF가 이를 참조한다.
 * 로그인 없이 볼 수 있다. 서비스를 평가하려는 사람에게 필요한 정보다.
 */
import Link from "next/link";
import { useEffect, useState } from "react";
import Hint from "@/components/Hint";
import { api, ApiError } from "@/lib/api";
import type { ModelInfo } from "@/lib/types";
import {
  Cards, DummyBanner, Figures, Fold, Note, PageTitle, Section,
} from "@/components/ui";

/** 왼쪽 목록에 세울 모델들.
 *
 * 지금 학습을 마친 것은 EDC Overall 하나다. 나머지 7종은 아직 모델이
 * 없지만 **학습 데이터는 이미 있다** — 어떤 경로를 보는 endpoint 인지와
 * 그 경로의 측정·양성 현황은 지금도 보여 줄 수 있다. 빈 화면이 아니라
 * 「무엇을 만들 것인가」를 담는 자리로 쓴다.
 *
 * `key` 는 activeRatio.endpoints 의 키와 같아야 한다.
 */
/** `intro` 는 EDC Overall 머리말과 같은 형식이다 — 무엇을 예측하는 모델인지,
 *  무엇을 양성으로 두고 학습했는지 두 문장. 선정 절차는 아래 표에 있다. */
const MODELS: Array<{ key: string; label: string; what: string; intro: string }> = [
  { key: "label_EDC_overall", label: "EDC Overall",
    what: "NR 5종 중 하나라도 양성이면 양성 · 정밀 검토와 시험 의뢰의 우선순위를 가르는 1차 선별 지표",
    intro: "" },
  { key: "NR-ER", label: "NR-ER",
    what: "에스트로겐 수용체 작용제(ER agonist) 활성 · EU·ECHA 의 EDC 판정에서 가장 먼저 확인하는 경로",
    intro: "NR-ER 은 분자 구조로부터 에스트로겐 수용체를 활성화하는지를 "
         + "예측하는 QSAR 모델입니다. Tox21 에스트로겐 수용체 작용제 "
         + "시험에서 반응한 물질을 양성으로 두고 학습했습니다." },
  { key: "NR-AR", label: "NR-AR",
    what: "안드로겐 수용체 작용제(AR agonist) 활성 · ER 과 함께 EDC 판정의 두 축",
    intro: "NR-AR 은 분자 구조로부터 안드로겐 수용체를 활성화하는지를 "
         + "예측하는 QSAR 모델입니다. Tox21 안드로겐 수용체 작용제 "
         + "시험에서 반응한 물질을 양성으로 두고 학습했습니다." },
  { key: "NR-Aromatase", label: "NR-Aromatase",
    what: "아로마테이스(CYP19A1) 저해 · 스테로이드 생합성 경로를 막아 호르몬 균형을 무너뜨리는 간접 기전",
    intro: "NR-Aromatase 는 분자 구조로부터 아로마테이스를 저해하는지를 "
         + "예측하는 QSAR 모델입니다. 아로마테이스는 남성호르몬을 "
         + "여성호르몬으로 바꾸는 효소이며, Tox21 아로마테이스 저해 "
         + "시험에서 반응한 물질을 양성으로 두고 학습했습니다." },
  { key: "NR-AhR", label: "NR-AhR",
    what: "아릴 하이드로카본 수용체 활성 · 다이옥신 유사 반응 · EDC 직접 경로는 아니나 병행해서 보는 독성 신호",
    intro: "NR-AhR 은 분자 구조로부터 아릴 하이드로카본 수용체를 "
         + "활성화하는지를 예측하는 QSAR 모델입니다. 다이옥신이 작동하는 "
         + "경로이며, Tox21 아릴 하이드로카본 수용체 시험에서 반응한 "
         + "물질을 양성으로 두고 학습했습니다." },
  { key: "NR-PPAR-gamma", label: "NR-PPAR-γ",
    what: "PPAR-γ 활성 · 지질과 당 대사를 교란해 비만·당뇨와 연결되는 대사성 경로",
    intro: "NR-PPAR-γ 는 분자 구조로부터 PPAR-γ 수용체를 활성화하는지를 "
         + "예측하는 QSAR 모델입니다. 지질과 당 대사를 조절하는 수용체이며, "
         + "Tox21 PPAR-γ 시험에서 반응한 물질을 양성으로 두고 학습했습니다." },
  { key: "NR-ER-LBD", label: "NR-ER-LBD",
    what: "에스트로겐 수용체 리간드 결합 · 결합만 해도 양성이며 작용제와 길항제를 가르지 않으므로 NR-ER 과 함께 읽는다",
    intro: "NR-ER-LBD 는 분자 구조로부터 에스트로겐 수용체의 리간드 결합 "
         + "부위에 붙는지를 예측하는 QSAR 모델입니다. 수용체를 활성화하지 "
         + "않고 붙기만 해도 양성이며, Tox21 에스트로겐 수용체 리간드 결합 "
         + "시험에서 반응한 물질을 양성으로 두고 학습했습니다." },
  { key: "NR-AR-LBD", label: "NR-AR-LBD",
    what: "안드로겐 수용체 리간드 결합 · 결합만 해도 양성이며 NR-AR 과 함께 읽는다",
    intro: "NR-AR-LBD 는 분자 구조로부터 안드로겐 수용체의 리간드 결합 "
         + "부위에 붙는지를 예측하는 QSAR 모델입니다. 수용체를 활성화하지 "
         + "않고 붙기만 해도 양성이며, Tox21 안드로겐 수용체 리간드 결합 "
         + "시험에서 반응한 물질을 양성으로 두고 학습했습니다." },
];

/** 접히는 섹션.
 *
 * 이 화면은 QMRF 한 장이라 표만 일곱 개다. 전부 펼쳐 두면 7,800px 짜리
 * 벽이 되어 무엇을 먼저 봐야 할지 사라진다. 자주 보는 것(성능 지표·한계)만
 * 펼쳐 두고 참고 자료는 접는다. `<details>` 라 자바스크립트가 없어도
 * 열리고, 브라우저 내 찾기(Ctrl+F)도 최신 브라우저에서는 접힌 내용을
 * 찾아 펼친다.
 */
/** Feature 블록 세 가지. 파일철 탭으로 하나씩 본다. */
const FEATURE_TABS = ["Descriptor", "MACCS", "Morgan"] as const;
type FeatureTab = (typeof FEATURE_TABS)[number];

export default function ModelPage() {
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [sel, setSel] = useState("label_EDC_overall");
  const [tab, setTab] = useState<FeatureTab>("Descriptor");
  const [mpage, setMpage] = useState(1);

  useEffect(() => {
    api.modelInfo().then(setInfo)
      .catch((e: unknown) =>
        setErr(e instanceof ApiError ? e.message : "모델 정보를 불러올 수 없습니다."));
  }, []);

  if (err) {
    return (
      <>
        <PageTitle eyebrow="모델 정보" title="모델 정보" sub="정보를 불러올 수 없습니다" />
        <div className="err">{err}</div>
        <Note>모델 서비스가 실행 중인지 확인하십시오 (기본 포트 8000).</Note>
      </>
    );
  }
  if (!info) return <div className="center"><span className="spin" /> 불러오는 중</div>;

  const n = info.descriptorStats.nMolecules;
  // 성능 지표는 전부 models/oof_errors.json 에서 온다. 화면에 수치를
  // 적어 두지 않는다 — 모델을 바꾸면 그 파일만 다시 만들면 된다.
  const oofM = info.oof?.metrics ?? {};
  const oofC = info.oof?.counts;
  const bands = info.model?.gradeBands ?? [];
  const sim = info.adReference.similarity ?? {};
  const lev = info.adReference.leverage ?? {};
  const euc = info.adReference.euclidean ?? {};
  // EDC Overall 라벨을 맨 위로 올린다. 나머지 7종은 endpoint 전용 모델이고
  // 조합·설정·임계값이 각자 다르다.
  const OVERALL = "label_EDC_overall";
  // 다른 endpoint 를 설명할 때 기준으로 삼는 값. 글자로 적어 두면
  // 라벨 집계를 다시 돌렸을 때 혼자 옛 값으로 남는다.
  const overallRatio = (info.activeRatio.endpoints ?? {})[OVERALL]?.active_ratio;
  // endpoint 7종 모델 사양 · endpoint 이름으로 찾는다. 7종이 갖춰지지
  // 않았으면 빈 표가 와서 아래 화면이 「모델 없음」 쪽으로 간다.
  const epSpec = Object.fromEntries(
    (info.model?.endpointModels?.endpoints ?? []).map((e) => [e.endpoint, e]),
  );
  const endpoints = Object.entries(info.activeRatio.endpoints ?? {})
    .sort(([a], [b]) => (a === OVERALL ? -1 : b === OVERALL ? 1 : 0));

  return (
    <>
      <PageTitle eyebrow="모델 정보" title="모델 정보" />
      <div className="mlay">
        <nav className="mside" aria-label="모델 목록">
          <div className="mside__h">모델</div>
          {MODELS.map((m) => {
            // Overall 은 이 모듈의 모델, 나머지 7종은 endpoint 전용 모델이
            // 올라와 있는지 따로 본다.
            const done = m.key === "label_EDC_overall"
              ? !!info.model?.ready
              : !!epSpec[m.key];
            return (
              <button
                key={m.key}
                className={"mside__i" + (sel === m.key ? " on" : "")}
                onClick={() => setSel(m.key)}
                disabled={!done}
                title={done ? undefined : "아직 학습된 모델이 없습니다"}
              >
                <span>{m.label}</span>
                {/* 8종 모두 학습을 마쳐 「학습 완료」는 더 알려 주는 게 없다.
                    아직 없는 모델만 표시한다. */}
                {done ? null : <small>준비 중</small>}
              </button>
            );
          })}
        </nav>
        <div className="mmain">
      {sel !== "label_EDC_overall" ? (
        <EndpointPanel
          model={MODELS.find((m) => m.key === sel)!}
          stat={info.activeRatio.endpoints?.[sel]}
          overallRatio={overallRatio}
          spec={epSpec[sel]}
          basis={info.model?.endpointModels?.thresholdBasis}
        />
      ) : (
      <>
      {info.model?.ready ? (
        <p className="info mdesc">
          <b>EDC Overall</b>은 분자 구조로부터 내분비계 교란 가능성을
          예측하는 QSAR 모델입니다. Tox21 핵수용체 5종(ER · AR ·
          Aromatase · AhR · PPAR-γ) 중 <b>하나라도 반응한 물질</b>을
          양성으로 두고 학습했습니다.
        </p>
      ) : (
        <DummyBanner />
      )}

      <Figures items={[
        info.model?.ready
          ? {
              t: "학습 물질",
              v: (info.model.trainedOn ?? 0).toLocaleString(),
              n: `Train · 양성 ${(info.model.positives ?? 0).toLocaleString()}건`,
            }
          : { t: "학습 물질", v: n.toLocaleString(), n: "Low Confidence 제외 후" },
        info.model?.ready
          ? {
              t: "Feature", v: (info.model.features?.total ?? 0).toLocaleString(),
              n: `Descriptor ${info.model.features?.descriptors?.length ?? 0} · `
                 + `MACCS ${info.model.features?.maccsUsed ?? 0} · `
                 + `Morgan ${(info.model.features?.morgan ?? 0).toLocaleString()}`,
            }
          : {
              t: "Feature 후보", v: "2,240",
              n: "Descriptor 18 · Flag 7 · MACCS 167 · Morgan 2048",
            },
        info.model?.ready && oofM.auprc != null
          ? {
              t: "AUPRC", v: oofM.auprc.toFixed(4),
              n: `${info.oof?.split ?? "random OOF"} · 양성비 `
                 + `${(oofM.prevalence ?? 0).toFixed(4)} 대비 `
                 + `${(oofM.auprcLift ?? 0).toFixed(2)}배`,
            }
          : info.model?.ready
          ? { t: "AUPRC", v: "—", n: "oof_errors.json 을 다시 만들어야 합니다" }
          : { t: "모델 상태", v: "미확정", n: info.model?.reason ?? "모델 파일 없음" },
        info.model?.ready
          ? {
              t: "판정 임계값",
              v: (info.model.threshold ?? 0).toFixed(4),
              n: info.model.thresholdBasis ?? "—",
            }
          : { t: "알고리즘", v: "—", n: "모델 파일 없음" },
      ]} />


      <Section label="성능 지표" />
      {info.model?.ready ? (
        <>
          <table className="rt">
            <tbody>
              <tr><td style={{ width: "26%" }}><b>판정 임계값</b></td>
                  <td>{info.model.threshold?.toFixed(4)} · {info.model.thresholdBasis}</td></tr>
              <tr><td><b>등급 경계</b></td>
                  <td>
                    High ≥ {(info.model.tHigh ?? 0).toFixed(4)} ·
                    Medium ≥ {(info.model.tLow ?? 0).toFixed(4)} · 그 아래 Low
                    <br />
                    <span className="t-dim">
                      양성 {(info.model.positives ?? 0).toLocaleString()}건 중
                      상위 20% · 상위 50% 자리 · 음성에는 등급을 매기지 않는다
                      {bands.length ? (
                        <> · 구간 실측 양성률{" "}
                          {bands.filter((b) => b.grade !== "등급 없음")
                                .map((b) => b.observedRate.toFixed(3)).join(" · ")}</>
                      ) : null}
                    </span>
                  </td></tr>
              {/* 아래 네 줄은 models/oof_errors.json 을 읽는다. 화면에
                  수치를 적어 두면 모델을 바꿔도 안 따라온다. */}
              <tr><td><b>AUPRC</b></td>
                  <td>{num(oofM.auprc, 4)}
                    {oofM.prevalence != null ? (
                      <span className="t-dim">
                        {" "}· 양성비 {oofM.prevalence.toFixed(4)} 대비 향상도{" "}
                        {(oofM.auprcLift ?? 0).toFixed(2)}배
                      </span>
                    ) : null}</td></tr>
              <tr><td><b>Recall · Precision</b></td>
                  <td>{num(oofM.recall, 4)} · {num(oofM.precision, 4)}</td></tr>
              <tr><td><b>F1 · MCC</b></td>
                  <td>{num(oofM.f1, 4)} · {num(oofM.mcc, 4)}</td></tr>
              <tr><td><b>혼동행렬</b></td>
                  <td>
                    {oofC
                      ? `TP ${oofC.TP.toLocaleString()} · FP ${oofC.FP.toLocaleString()}`
                        + ` · FN ${oofC.FN.toLocaleString()} · TN ${oofC.TN.toLocaleString()}`
                      : "—"}
                    {oofC && info.oof?.nTotal ? (
                      <span className="t-dim">
                        {" "}· 예측 양성 {(oofC.TP + oofC.FP).toLocaleString()} /{" "}
                        {info.oof.nTotal.toLocaleString()} (
                        {((oofC.TP + oofC.FP) / info.oof.nTotal * 100).toFixed(1)}%)
                      </span>
                    ) : null}
                  </td></tr>
              <tr><td><b>학습</b></td>
                  <td>{info.model.trainedOn?.toLocaleString()}건 · 양성 {info.model.positives?.toLocaleString()}건</td></tr>
            </tbody>
          </table>
        </>
      ) : (
        <div className="warn">
          <b>모델이 연결되지 않았습니다.</b> {info.model?.reason}
        </div>
      )}

      <Section label="Feature" />
      <div className="tabs">
        {FEATURE_TABS.map((t) => (
          <button
            key={t}
            className={tab === t ? "on" : undefined}
            onClick={() => setTab(t)}
          >
            {t}
            <span className="tabs__n">
              {t === "Descriptor" ? info.model?.features?.descriptors?.length ?? 0
                : t === "MACCS" ? info.model?.features?.maccsUsed ?? 0
                : (info.model?.features?.morgan ?? 0).toLocaleString()}
            </span>
          </button>
        ))}
      </div>

      {tab === "Descriptor" ? (
        <>
          <div className="dgrid">
            {info.descriptors
              .filter((d) => info.model?.features?.descriptors?.includes(d.column))
              .map((d) => (
                <div key={d.column} className="dgrid__i">
                  <div className="dgrid__h">
                    <b className="mono">{d.column}</b>
                    <span>{d.nameKo}</span>
                  </div>
                  <p>
                    {d.definition}
                    {d.unit && d.unit !== "unitless"
                      ? <span className="t-dim"> · {d.unit}</span> : null}
                  </p>
                </div>
              ))}
          </div>
        </>
      ) : tab === "MACCS" ? (
        <>
          <p className="t-body" style={{ margin: "0 0 10px" }}>
            MDL 사가 정의한 구조 키 집합(MACCS keys)의 이진 지문입니다. 각
            비트는 미리 지정된 SMARTS 부분구조 패턴의 <b>존재 여부</b>를 0 또는
            1로 나타냅니다.
          </p>
          <p className="t-body" style={{ margin: "0 0 10px" }}>
            167개 가운데 두 가지 기준으로 17개를 제외하고{" "}
            <b>{info.model?.features?.maccsUsed ?? 0}개</b>를 사용합니다.
            학습셋 <b>전 건 0 인 상수 비트 5개</b>(0 · 1 · 2 · 4 · 166)와,
            다른 비트와 <b>상관계수 0.95 이상</b>인 비트 12개입니다.
          </p>
          {(() => {
            // 150개를 한 번에 쌓으면 탭 하나가 화면을 다 먹는다. 15개씩 끊는다.
            const all = info.model?.features?.maccsBits ?? [];
            const per = 15;
            const pages = Math.ceil(all.length / per) || 1;
            const cur = Math.min(mpage, pages);
            return (
              <>
                <table className="rt" style={{ marginTop: 14 }}>
                  <thead>
                    <tr>
                      <th style={{ width: "8%" }}>비트</th>
                      <th style={{ width: "22%" }}>설명</th>
                      <th style={{ width: "42%" }}>부분구조 (SMARTS)</th>
                      <th className="num">해당 구조를 가진 분자</th>
                    </tr>
                  </thead>
                  <tbody>
                    {all.slice((cur - 1) * per, cur * per).map((b) => (
                      <tr key={b.bit}>
                        <td className="mono">{b.bit}</td>
                        <td>
                          {b.label ?? <span className="t-dim">—</span>}
                        </td>
                        <td className="mono">
                          {b.smarts ?? <span className="t-dim">RDKit 내부 처리</span>}
                        </td>
                        <td className="num">
                          {b.nActive.toLocaleString()}건
                          {b.ratio != null
                            ? <span className="t-dim"> {(b.ratio * 100).toFixed(1)}%</span>
                            : null}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                {pages > 1 ? (
                  <div className="pager">
                    <button className="btn btn-sm" disabled={cur === 1}
                            onClick={() => setMpage(cur - 1)}>이전</button>
                    {Array.from({ length: pages }, (_, i) => i + 1).map((n) => (
                      <button key={n} className={"btn btn-sm" + (n === cur ? " on" : "")}
                              onClick={() => setMpage(n)}>{n}</button>
                    ))}
                    <button className="btn btn-sm" disabled={cur === pages}
                            onClick={() => setMpage(cur + 1)}>다음</button>
                  </div>
                ) : null}
              </>
            );
          })()}
        </>
      ) : (
        <>
          <p className="t-body" style={{ margin: "0 0 10px" }}>
            Morgan fingerprint 는 각 원자를 중심으로 반지름 r 까지의{" "}
            <b>원형 부분구조</b>
            <Hint title="원형 부분구조 (circular substructure)">
              중심 원자에서 결합을 따라 r 단계 안에 들어오는 원자와 결합의
              묶음입니다. r 을 0 · 1 · 2 로 늘려 가며 각 단계의 환경을
              따로 식별자로 만듭니다.
            </Hint>
            를 반복 확장하며 식별자를 생성하는 구조 기술자입니다. 본 모델은
            radius = 2 를 적용하며 이는 <b>ECFP4</b>
            <Hint title="ECFP4">
              Extended-Connectivity FingerPrint. 뒤의 숫자는 반지름이 아니라
              지름(diameter)이라 radius 2 가 ECFP4 에 대응합니다.
            </Hint>
            에 해당합니다. 각 원자 환경은 정수 해시로 표현됩니다.
          </p>
          <p className="t-body" style={{ margin: "0 0 10px" }}>
            해시는 비한정 공간에 분포하므로 고정 차원으로 <b>축약</b>
            <Hint title="접기 (folding)">
              범위가 넓은 해시를 정해진 비트 수 안으로 눌러 넣는 과정입니다.
              어떤 방식을 쓰든 정보 손실이 생기며, 그 손실의 성격이 방식마다
              다릅니다.
            </Hint>
            해야 합니다. 통상 쓰이는 modulo folding(hash mod n)은 서로 다른
            원자 환경이 동일 비트에 사상되는 <b>비트 충돌</b>
            <Hint title="비트 충돌 (bit collision)">
              서로 다른 부분구조가 같은 칸에 들어가는 현상입니다. 그 칸이
              켜졌을 때 어느 구조 때문인지 구분할 수 없게 됩니다.
            </Hint>
            을 허용하며, 비트와 부분구조 간 역추적이 불가능합니다.
          </p>
          <p className="t-body" style={{ margin: "0 0 10px" }}>
            본 모델은 <b>frequency-based folding</b>
            <Hint title="frequency-based folding">
              해시를 나머지 연산으로 흩뿌리는 대신, 학습셋에서 출현 빈도가
              높은 원자 환경부터 상위 n 개를 골라 각각에 비트를 1:1 로
              배정하는 축약 방식입니다. 충돌이 구조적으로 0 이고 비트 단위
              역추적이 가능한 대신, <b>어휘가 데이터에 의존</b>하므로 어휘를
              만든 분할 밖의 원자 환경은 표현되지 않습니다.
            </Hint>
            을 적용합니다. 학습셋의{" "}
            <b>문서빈도</b>
            <Hint title="문서빈도 (document frequency)">
              해당 부분구조가 <b>몇 개의 분자에서 출현했는가</b>입니다. 한
              분자 안에서 여러 번 나와도 1 로 셉니다.
            </Hint>
            상위 {(info.model?.features?.morgan ?? 0).toLocaleString()}개 원자
            환경을 <b>어휘</b>로 선정하고 각 환경에 비트를 1:1 대응시킵니다.
            충돌이 구조적으로 0 이므로 비트 단위 역추적이 가능합니다.
          </p>
          <Note className="note-top">
            어휘가 학습셋에 의존하므로 어휘 밖 원자 환경은 변환 과정에서
            소실됩니다. 어휘 적합(fit)은 학습 분할에서만 수행하고 검증·평가
            분할에는 변환(transform)만 적용합니다.
          </Note>
        </>
      )}

      <Fold group="qmrf" label="전처리 이력">
        <Section label="전처리 이력" hint="QMRF 6.6" />
        <table className="rt">
          <thead>
            <tr>
              <th style={{ width: "22%" }}>단계</th>
              <th style={{ width: "11%" }}>진입</th>
              <th style={{ width: "11%" }}>제외</th>
              <th style={{ width: "40%" }}>사유</th>
              <th>잔여</th>
            </tr>
          </thead>
          <tbody>
            {(info.preprocess.steps ?? []).map((s) => (
              <tr key={s.step}>
                <td>{s.step}</td>
                <td className="num">{s.n_in.toLocaleString()}</td>
                <td className="num">{s.n_excluded.toLocaleString()}</td>
                <td>{s.reason}</td>
                <td className="num">{s.n_out.toLocaleString()}</td>
              </tr>
            ))}
          </tbody>
        </table>

      </Fold>

      <Fold group="qmrf" label="Endpoint별 Active 비율">
        <Section label="Endpoint별 Active 비율" hint="QMRF 6.5 · Recall 우선 설계의 근거" />
        <table className="rt">
          <thead>
            <tr>
              <th style={{ width: "28%" }}>Endpoint</th>
              <th style={{ width: "15%" }}>Active</th>
              <th style={{ width: "15%" }}>측정됨</th>
              <th style={{ width: "18%" }}>Active 비율</th>
              <th>결측</th>
            </tr>
          </thead>
          <tbody>
            {endpoints.map(([k, v]) => {
              const ratio = v.active_ratio ?? 0;
              return (
                <tr
                  key={k}
                  className={k === OVERALL ? "lead"
                    : ratio > 0 && ratio < 0.05 ? "hot" : ""}
                >
                  <td>{k === OVERALL ? <b>{k}</b> : k}</td>
                  <td className="num">{v.n_active.toLocaleString()}</td>
                  <td className="num">{v.n_measured.toLocaleString()}</td>
                  <td className="num">{(ratio * 100).toFixed(1)}%</td>
                  <td className="num mono">{v.n_missing.toLocaleString()}</td>
                </tr>
              );
            })}
          </tbody>
        </table>

      </Fold>

      <Fold group="qmrf" label="적용범위 기준">
        <Section label="적용범위 기준" hint="QMRF 5.2 · 5.4" />
        <Note>
          학습 물질 {(info.model?.trainedOn ?? 0).toLocaleString()}건의 고유
          Murcko scaffold
          <Hint
            title="Murcko scaffold"
            img="/img/murcko.svg"
            imgAlt="비스페놀A 와 비스페놀F · 붉은 부분이 치환기"
          >
            분자에서 <b>치환기</b>(고리나 사슬의 수소 자리에 붙은 원자 덩어리)를
            떼고, <b>고리와 고리를 잇는 연결부만 남긴 골격</b>입니다. 아래 그림에서
            붉은 부분이 치환기입니다 — 두 예시는 치환기를 제외한 골격이 같아
            하나로 셉니다.
          </Hint>
          는 <b>{(sim.n_unique_scaffolds ?? 0).toLocaleString()}종</b>
          입니다 — <b>평균{" "}
          {((info.model?.trainedOn ?? 0) / (sim.n_unique_scaffolds || 1)).toFixed(1)}개
          물질이 하나의 공통 골격을 가집니다.</b> 유사도 기준을 잡을 때
          같은 골격을 가진 물질은 제외하고 측정합니다.
        </Note>
        <table className="rt">
          <thead>
            <tr>
              <th style={{ width: "15%" }}>방법</th>
              <th style={{ width: "17%" }}>기준값</th>
              <th style={{ width: "54%" }}>산출 근거</th>
              <th>적용</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>분자기술자 영역</td>
              <td className="mono">학습셋 Min ~ Max</td>
              <td>
                모델이 쓰는 Descriptor {info.adReference.columns?.length ?? 12}개를
                학습셋 최솟값~최댓값과 비교. 하나라도 벗어나면 범위 밖으로 본다.
                계산에 실패해 중앙값으로 대치된 기술자는 판정에서 제외하고
                별도 표시
              </td>
              <td>적용</td>
            </tr>
            <tr>
              <td>구조 단편 영역</td>
              <td className="mono">MACCS {info.fingerprintBits.maccs_n_used ?? "—"}/167 사용</td>
              <td>
                학습셋 미출현 비트가 플레이스홀더 2개 · 러더포듬 · 악티늄족뿐이라
                우라늄·토륨 화합물이 아니면 발동하지 않음
              </td>
              <td>적용</td>
            </tr>
            <tr>
              <td>Tanimoto 유사도</td>
              <td className="mono">≥ {sim.threshold ?? "—"}</td>
              <td>
                같은 Murcko scaffold를 제외한 최근접 유사도 분포 하위{" "}
                {sim.percentile_used ?? 10}%. 전체 분포 기준으로 잡으면 
                {sim.threshold_if_all_basis ?? "—"}로 올라가 신규 물질을 과도하게
                탈락시킴
              </td>
              <td>적용</td>
            </tr>
            <tr>
              <td>Leverage</td>
              <td className="mono">≤ {lev.threshold?.toFixed(5) ?? "—"}</td>
              <td>
                3p/n · p={lev.p} n={lev.n}. Descriptor 공간에서만 계산해야 의미가
                있음. 학습셋 {((lev.train_exceed_ratio ?? 0) * 100).toFixed(1)}% 초과
              </td>
              <td>적용</td>
            </tr>
            <tr>
              <td>Euclidean 거리</td>
              <td className="mono">≤ {euc.train_max_pairwise ?? "—"}</td>
              <td>
                학습셋 최대 쌍거리 기준 · 평균 쌍거리 {euc.train_mean_pairwise ?? "—"}.
                Test 1,408건의 거리가 평균 36.08 로 기준 {euc.train_max_pairwise ?? "—"}{" "}
                바로 아래에 몰려 있어(97.9%가 기준의 80% 초과) 탈락은 1건뿐.
                거의 모든 물질이 같은 값을 받아 변별력이 없음
              </td>
              <td>제외</td>
            </tr>
            <tr>
              <td>희소 원소</td>
              <td className="mono">학습셋 5건 미만 원소 없음</td>
              <td>
                구조 단편 영역을 보강하는 후보. 학습셋 원소{" "}
                {info.elementInventory.n_elements ?? "—"}종 대부분이 1~3건뿐이라
                원소가 존재해도 학습 근거가 없음
              </td>
              <td>계산만</td>
            </tr>
          </tbody>
        </table>
        <Note>
          방법 하나라도 벗어나면 적용범위 외로 봅니다. 6개 방법을 모두 계산하고
          방법별 탈락 비율을 확인한 뒤, 위 4개를 종합 판정에 반영합니다. Euclidean
          거리와 희소 원소는 수치만 계산하고 판정에는 쓰지 않습니다 — Leverage를
          빼면 학습셋에서 아무것도 걸러지지 않습니다.
        </Note>

      </Fold>

      <Fold group="qmrf" label="문서 체계">
        <Section label="문서 체계" />
        <table className="rt">
          <thead>
            <tr>
              <th style={{ width: "20%" }}>문서</th>
              <th style={{ width: "13%" }}>단위</th>
              <th style={{ width: "26%" }}>생성</th>
              <th>내용</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><b>Screening Report</b></td>
              <td>물질 1개</td>
              <td>(주)켐토피아</td>
              <td>전체 endpoint · 등급 · Risk Flag · 유사물질 · 자체 양식</td>
            </tr>
            <tr>
              <td><b>QPRF</b></td>
              <td>예측 1개</td>
              <td>(주)켐토피아</td>
              <td>OECD 5원칙 대응 4대섹션</td>
            </tr>
            <tr>
              <td><b>QMRF</b></td>
              <td>모델 1개</td>
              <td>분석가 · 1회 작성 후 고정</td>
              <td>모델 자체의 문서 · 모든 QPRF가 이를 참조</td>
            </tr>
          </tbody>
        </table>

      </Fold>

      <Section label="한계" hint="명시 사항 · QMRF 5.1" />
      <div className="panel">
        <ul style={{ fontSize: "var(--fs-body)", lineHeight: 1.95, paddingLeft: 18, margin: 0 }}>
          {info.limitations.map((l) => <li key={l}>{l}</li>)}
        </ul>
      </div>

      </>
      )}
        </div>
      </div>
    </>
  );
}

/** endpoint 하나의 화면.
 *
 * 모델이 있으면 그 사양과 성능을, 없으면 **학습 데이터 현황**만 보여 준다.
 * 없는 값을 칸만 만들어 두면 비어 있는 표가 모델이 있는 것처럼 보이므로
 * 성능 지표는 모델이 있을 때만 적는다. 학습 데이터 현황은 Tox21 실측이라
 * 어느 쪽이든 사실이다.
 */
function EndpointPanel(
  { model, stat, overallRatio, spec, basis }: {
    model: { key: string; label: string; what: string; intro: string };
    stat?: { n_active: number; n_measured: number;
             active_ratio: number | null; n_missing: number };
    /** 비교 기준이 되는 EDC Overall 의 Active 비율 · 라벨 집계에서 온다. */
    overallRatio?: number | null;
    /** 이 endpoint 의 모델 사양 · `core/predict_endpoints.status()`. 없으면 미구축. */
    spec?: {
      model: string; combo: string; config: string; blocks: string;
      blocksRaw?: string;
      dim: number; dimAfterVariance: number; threshold: number;
      trainedOn: number; positives: number; positiveRate: number;
      oofAuprc: number; oofAuroc: number; thresholdRecall: number;
      topRatio?: number;
      test?: Record<"test1" | "test2" | "merged", TestPerf>;
    };
    /** 임계값을 어떻게 잡았는지 · 7종이 같은 규칙을 쓴다. */
    basis?: string;
  },
) {
  return (
    <>
      {spec ? (
        <p className="info mdesc">{model.intro}</p>
      ) : (
        <div className="warn">
          <b>{model.label} 모델은 아직 없습니다.</b> 학습을 마친 모델은
          EDC Overall 하나입니다. 판정 화면에 보이는 이 endpoint 의 값은
          자리표시이며 실제 예측이 아닙니다.
        </div>
      )}

      {spec ? (
        <>
          {/* EDC Overall 화면과 같은 구성 — 요약 숫자 넉 장 → 성능 지표 표 →
              Feature → 평가 대상 → 학습 데이터 현황 → 한계. */}
          <Figures items={[
            { t: "학습 물질", v: spec.trainedOn.toLocaleString(),
              n: `Train · 양성 ${spec.positives.toLocaleString()}건` },
            { t: "Feature", v: spec.dim.toLocaleString(),
              n: spec.blocks },
            { t: "AUPRC", v: spec.oofAuprc.toFixed(4),
              n: `Train Frozen 5-Fold OOF · 양성비 `
                 + `${spec.positiveRate.toFixed(4)} 대비 `
                 + `${(spec.oofAuprc / spec.positiveRate).toFixed(2)}배` },
            { t: "판정 임계값", v: spec.threshold.toFixed(4),
              n: `${basis ?? "학습 양성 비율"} `
                 + `${((spec.topRatio ?? 0) * 100).toFixed(2)}% 지점` },
          ]} />

          <Section label="성능 지표" />
          <table className="rt">
            <tbody>
              <tr><td style={{ width: "26%" }}><b>판정 임계값</b></td>
                  <td>{spec.threshold.toFixed(4)} ·{" "}
                    {basis ?? "학습 양성 비율"}{" "}
                    {((spec.topRatio ?? 0) * 100).toFixed(2)}% 지점
                    <br />
                    <span className="t-dim">
                      폴드 OOF 점수를 내림차순으로 세워 학습 양성 비율만큼
                      내려간 자리의 점수 · EDC Overall 과 같은 방식이며
                      endpoint 마다 양성 비율이 달라 임계값도 다르다
                    </span></td></tr>
              <tr><td><b>알고리즘</b></td>
                  <td>{spec.model} · {spec.combo} {spec.config}
                    <br /><span className="t-dim">
                      입력 {spec.dim.toLocaleString()}열
                      {spec.dimAfterVariance !== spec.dim
                        ? ` · 분산 0 제거 후 ${spec.dimAfterVariance.toLocaleString()}열`
                        : " · 분산 0 열 없음"}
                    </span></td></tr>
              <tr><td><b>AUPRC · AUROC</b></td>
                  <td>{spec.oofAuprc.toFixed(4)} · {spec.oofAuroc.toFixed(4)}
                    <span className="t-dim"> · Train Frozen 5-Fold out-of-fold</span></td></tr>
              {spec.test ? (
                <>
                  <tr><td><b>독립 Test AUPRC</b></td>
                      <td>{spec.test.merged.auprc.toFixed(4)}
                        <span className="t-dim">
                          {" "}· 95% 구간 {spec.test.merged.auprcLo.toFixed(3)} ~{" "}
                          {spec.test.merged.auprcHi.toFixed(3)} · AUROC{" "}
                          {spec.test.merged.auroc.toFixed(4)}
                        </span>
                        <br />
                        <span className="t-dim">
                          Test1 {spec.test.test1.auprc.toFixed(4)}(양성{" "}
                          {spec.test.test1.positives}건) · Test2{" "}
                          {spec.test.test2.auprc.toFixed(4)}(양성{" "}
                          {spec.test.test2.positives}건) · Test2 는 표본이 작아
                          단독으로 읽지 않는다
                        </span></td></tr>
                  <tr><td><b>Recall · Precision</b></td>
                      <td>{spec.test.merged.recall.toFixed(4)} ·{" "}
                        {spec.test.merged.precision.toFixed(4)}
                        <span className="t-dim">
                          {" "}· 독립 Test 에 임계값 {spec.threshold.toFixed(4)} 를 적용
                        </span>
                        {spec.test.merged.topk ? (
                          <>
                            <br />
                            <span className="t-dim">
                              참고 · 같은 비율로 이 묶음에서 다시 자르면 Recall{" "}
                              {spec.test.merged.topk.recall.toFixed(4)} ·
                              Precision {spec.test.merged.topk.precision.toFixed(4)}
                              {" "}(상위 {spec.test.merged.topk.k}건)
                            </span>
                          </>
                        ) : null}</td></tr>
                  <tr><td><b>혼동행렬</b></td>
                      <td>
                        TP {spec.test.merged.tp} · FP {spec.test.merged.fp} ·{" "}
                        FN {spec.test.merged.fn} ·{" "}
                        TN {spec.test.merged.tn.toLocaleString()}
                        <span className="t-dim">
                          {" "}· 예측 양성 {spec.test.merged.predPositive} /{" "}
                          {spec.test.merged.n.toLocaleString()} (
                          {(spec.test.merged.predPositive / spec.test.merged.n * 100)
                            .toFixed(1)}%)
                        </span></td></tr>
                </>
              ) : null}
              <tr><td><b>학습</b></td>
                  <td>{spec.trainedOn.toLocaleString()}건 · 양성{" "}
                    {spec.positives.toLocaleString()}건 ·{" "}
                    {(spec.positiveRate * 100).toFixed(2)}%</td></tr>
            </tbody>
          </table>
          {spec.test ? (
            <Note className="note-top">
              독립 Test 는 모델 선정을 끝낸 뒤 Test1 1,126건 + Test2 282건을 한 번만
              열어 잰 값입니다. 학습 성능(AUPRC {spec.oofAuprc.toFixed(4)})이 Test
              95% 구간{" "}
              {spec.oofAuprc >= spec.test.merged.auprcLo
               && spec.oofAuprc <= spec.test.merged.auprcHi
                ? "안에 들어오므로 과적합이라 볼 근거는 없습니다."
                : "밖이라 차이를 따로 보아야 합니다."}
            </Note>
          ) : null}

          <Section label="Feature" hint="이 모델이 실제로 쓰는 입력 블록" />
          <Note>{spec.blocks} · 합계 {spec.dim.toLocaleString()}열
            {spec.dimAfterVariance !== spec.dim
              ? ` · 분산 0 열을 뺀 ${spec.dimAfterVariance.toLocaleString()}열로 학습`
              : ""}</Note>
          <p className="t-body" style={{ maxWidth: "72ch" }}>
            EDC Overall 과 <b>다른 조합</b>을 씁니다. endpoint 마다 전수 교차검증으로
            고른 조합이 달라, 같은 물질이라도 모델마다 입력이 다릅니다.
          </p>
        </>
      ) : null}

      <Section label="평가 대상 작용점" hint="Tox21 시험 항목 · 규제 검토에서의 쓰임" />
      <p className="t-body" style={{ maxWidth: "72ch" }}>{model.what}</p>

      <Section label="학습 데이터 현황" hint="Tox21 실측 · 모델과 무관하게 이미 있는 값" />
      {stat ? (
        <>
          <Figures items={[
            { t: "측정된 물질", v: stat.n_measured.toLocaleString(),
              n: `미측정 ${stat.n_missing.toLocaleString()}건` },
            { t: "Active", v: stat.n_active.toLocaleString(), n: "실험에서 반응한 물질" },
            { t: "Active 비율",
              v: stat.active_ratio != null
                ? (stat.active_ratio * 100).toFixed(2) + "%" : "—",
              n: "측정된 물질 기준" },
          ]} />
          <Note className="note-top">
            Active 비율이 낮을수록 양성이 드물어 학습이 어렵습니다.
            EDC Overall({overallRatio != null
              ? (overallRatio * 100).toFixed(1) + "%" : "—"})보다 훨씬 낮은 endpoint 는 같은 방식으로
            학습하면 Recall 이 크게 떨어집니다 — {spec
              ? "이 모델의 임계값을 EDC Overall 과 따로 잡은 이유입니다."
              : "이 모델을 만들 때 임계값과 등급 경계를 따로 잡아야 하는 이유입니다."}
          </Note>
        </>
      ) : (
        <Note>이 endpoint 의 학습 데이터 현황이 없습니다.</Note>
      )}
    </>
  );
}

/** 산출물에서 온 수치 하나 · 없으면 「—」. 화면이 숫자를 지어내지 않게
 *  기본값 0 으로 떨어뜨리지 않는다. */
/** 독립 Test 성능 · 고정 임계값으로 자른 결과 (`topk` 는 참고값). */
type TestPerf = {
  n: number; positives: number;
  auprc: number; auprcLo: number; auprcHi: number; auroc: number;
  threshold: number; predPositive: number;
  tp: number; fp: number; fn: number; tn: number;
  recall: number; precision: number;
  topk?: { k: number; tp: number; fp: number; fn: number;
           recall: number; precision: number };
};


function num(v: number | undefined | null, digits: number) {
  return v == null ? "—" : v.toFixed(digits);
}
