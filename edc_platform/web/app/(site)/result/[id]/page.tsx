"use client";

/** 판정 결과 · 물질 상세
 *
 * URL에 analysisId가 들어가므로 새로고침해도 결과가 유지되고 공유도 된다.
 * Streamlit 판에서 session_state가 새로고침을 못 버텼던 약점이 해결된다.
 *
 * 방금 판정한 경우 sessionStorage에 있는 결과를 그대로 쓰고, 없으면 API로
 * 다시 계산한다. 재계산은 이미 과금된 건이므로 크레딧을 차감하지 않는다.
 *
 * 화면 구성을 Screening Report 구성과 일치시킨다. 화면에서 본 것이 그대로
 * 문서로 나오므로 컨설턴트가 두 번 학습하지 않는다.
 */
import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";
import { api, ApiError, assessmentKey, readAssessmentCache } from "@/lib/api";
import type { Assessment, LocalXai, MaccsBit } from "@/lib/types";
import { useAuth } from "@/components/AuthProvider";
import { RequestModal } from "@/components/RequestModal";
import {
  AnalogCard, Badge, Cards, ContribRows, CustomerExplain, Disclaimer, DummyBanner, Fold,
  Gauges, Note, StructureSignals,
  PageTitle, RiskMatrix, Section, Structure, Svg,
} from "@/components/ui";

export default function ResultPage() {
  const { id } = useParams<{ id: string }>();
  const { user, loading } = useAuth();
  const [a, setA] = useState<Assessment | null>(null);
  const [err, setErr] = useState<string | null>(null);
  // 검토 요청 폼. 결과를 띄워 둔 채로 적게 하려고 모달로 연다.
  const [ask, setAsk] = useState(false);

  useEffect(() => {
    const key = assessmentKey(id);
    const cached = readAssessmentCache(id);
    if (cached) {
      try { setA(JSON.parse(cached) as Assessment); return; } catch { /* 재계산한다 */ }
    }
    api.reopen(Number(id))
      .then((r) => {
        setA(r.assessment);
        try { sessionStorage.setItem(key, JSON.stringify(r.assessment)); } catch { /* 용량 초과 무시 */ }
      })
      .catch((e: unknown) =>
        setErr(e instanceof ApiError ? e.message : "결과를 불러올 수 없습니다."));
  }, [id]);

  if (loading) return <div className="center"><span className="spin" /> 확인 중</div>;
  if (!user) {
    return (
      <>
        <PageTitle eyebrow="판정 결과" title="판정 결과" sub="로그인이 필요합니다" />
        <Link href="/login" className="btn btn-p">로그인</Link>
      </>
    );
  }
  if (err) {
    return (
      <>
        <PageTitle eyebrow="판정 결과" title="판정 결과" sub="결과를 불러올 수 없습니다" />
        <div className="err">{err}</div>
        <div className="row">
          <Link href="/assess" className="btn btn-p">물질 등록</Link>
          <Link href="/history" className="btn">분석 내역</Link>
        </div>
      </>
    );
  }
  if (!a) return <div className="center"><span className="spin" /> 판정 결과를 불러오는 중</div>;

  const i = a.identity;
  const held = a.withheld;

  /** 같은 근거를 **깊이만 달리** 보여준다 (ChemScope 와 같은 원리).
   *
   *   deep  분석가·컨설턴트 — 수치·표·게이지를 전부 편다
   *   raw   분석가만         — 적용범위 판정의 원시 표
   *   고객   결론과 유사물질만. 임계값·확률 같은 내부 수치는 칩으로 바꾼다.
   */
  const tier = user?.tier ?? "customer";
  const deep = tier !== "customer";
  const raw = tier === "analyst";

  /** 고객용 적용범위 · 숫자 대신 한 줄. 임계값과 방법 이름은 내부 언어다. */
  const AdChip = (
    <>
      <Section label="적용범위" hint="모델이 이 물질을 판단할 수 있는 범위인가" />
      <p className="t-body">
        <span className={"bdg " + (a.ad.within ? "b-low" : "b-med")}>
          {a.ad.within ? "학습 구조와 비교적 유사한 범위" : "구조적 참고 근거가 제한된 범위"}
        </span>
      </p>
      <Note>
        구조 유사도는 예측 정확도와 같지 않으며 최종 판정을 대신하지 않습니다.
      </Note>
    </>
  );

  const AdTable = (
    <Fold label="적용범위 판정" hint="QPRF 3.3.가 · 신뢰 가능한 화학 구조 범위 판정">
      {/* 네 관문을 **한 구역에서 동시에** 본다. 그림을 다른 구역에
          흩어 두면 발표 중에 스크롤해야 하고, 그 순간 「넷을 다 봤다」가
          전달되지 않는다.

          관문마다 재는 것이 달라 그림 모양도 다르다 — 범위 안인가,
          얼마나 흔한 조각인가, 얼마나 닮았나, 분포의 어디쯤인가. 대신
          문법을 맞췄다. 빨간 점선이 기준, 진한 표시가 이 물질, 분홍이
          위험 구역이다. 안전한 방향이 관문마다 반대인 것을 외우게 하지
          않고 **분홍이 칠해진 쪽이 위험**으로 읽게 했다.

          앞선 시도 둘은 뺐다 — 막대 넷(AdGrid)은 안전 방향이 서로 반대인
          데다 안전 구간 색이 바탕과 구분되지 않았고, PCA 산점도는 12차원을
          2차원으로 눌러 **판정과 어긋나 보였다.** */}
      <div className="adp">
        {([
          ["분자기술자 영역", "12개 값의 학습 자료 범위 포함 여부",
           a.charts?.adDescriptors, a.ad.descriptorRangeOk],
          ["구조 단편 영역", "구조 조각의 학습 자료 포함 여부",
           a.charts?.adFragments, a.ad.fragmentsCovered],
          ["구조 유사도", "가장 닮은 학습 물질과의 Tanimoto 거리",
           a.charts?.adSimilarity, a.ad.maxSimilarity >= a.ad.similarityThreshold],
          ["Leverage", "학습 분포 중심에서의 거리",
           a.charts?.adLeverage,
           a.ad.leverage == null || a.ad.leverageThreshold == null
             || a.ad.leverage <= a.ad.leverageThreshold],
        ] as Array<[string, string, string | undefined, boolean]>)
          .filter(([, , svg]) => svg)
          .map(([title, sub, svg, pass]) => (
            <section key={title} className={"adp__c" + (pass ? "" : " bad")}>
              <header>
                <b>{title}</b>
                <span className={"adp__v " + (pass ? "adp__v--ok" : "adp__v--no")}>
                  {pass ? "통과" : "탈락"}
                </span>
              </header>
              <p className="adp__s">{sub}</p>
              <Svg html={svg as string} />
            </section>
          ))}
      </div>

      {a.ad.outOfRange.length ? (
        <p className="adp__x">범위 밖 · {a.ad.outOfRange.join(", ")}</p>
      ) : null}

      {/* 적용범위 산점도 · 뺀다.
          12차원을 2차원으로 누른 그림이라 눈에 들어오지 않았고, 무엇보다
          **판정과 어긋나 보였다** — Leverage 로 탈락한 물질이 구름 안쪽에
          찍힌다. 튀는 방향이 눌려 사라진 축에 있기 때문이다.
          그리는 코드(charts.ad_space · app._ad_pca)는 그대로 두었다.
      {a.charts?.adSpace ? (
        <div className="adsp">
          <Svg html={a.charts.adSpace} />
          <p className="adsp__n">
            학습 물질 5,631개를 주성분 2개로 눌러 그린 그림입니다. 위치
            참고용이며 <b>적용범위 판정은 위 네 기준으로</b> 합니다.
          </p>
        </div>
      ) : null}
      */}
      <Note>
        본 모델은 in vitro 데이터 기반이며 체내 대사를 반영하지 않습니다.
        적용 중인 방법 하나라도 벗어나면 적용범위 외로 봅니다.
      </Note>
      {a.ad.imputedDescriptors.length ? (
        <Note>
          계산 불가로 학습 자료 중앙값으로 대치한 기술자 ·{" "}
          {a.ad.imputedDescriptors.join(", ")}
        </Note>
      ) : null}
    </Fold>
  );

  return (
    <div className="w80">
      <PageTitle
        title="판정 결과"
        sub={(i.chemicalName ?? i.smiles) + (i.cas ? " · CAS " + i.cas : "")}
      />
      {a.isDummy ? <DummyBanner /> : null}

      {/* 고객에게는 **확률 원값도 Risk Flag 도 내지 않는다.**
          확률은 분석 내역에서도 감추는 값이고, Risk Flag 는 endpoint 7종에서
          나오는데 그 7종이 아직 자리표시값이다. 모델이 없는 숫자를 카드로
          띄우면 고객은 측정값으로 읽는다. */}
      {held ? (
        <Cards
          accent="판정 보류"
          items={deep ? [
            { t: "검토 등급", v: "판정 보류", n: a.action },
            { t: "적용범위 (AD)", v: a.ad.verdictKo, n: "탈락 · " + a.ad.failedMethods.join(", ") },
            { t: "EDC 종합 판정", v: "제시 불가", n: "참고값 " + a.overallProbability.toFixed(2) },
            { t: "Risk Flag", v: "—", n: "적용범위 외이므로 산출하지 않음" },
          ] : [
            { t: "검토 상태", v: "전문가 검토 필요", n: a.action },
            { t: "적용범위", v: a.ad.verdictKo, n: "모델이 판단할 범위를 벗어났습니다" },
          ]}
        />
      ) : (
        <Cards
          accent={a.grade}
          items={deep ? [
            // **강조는 결론에 준다.** 검토 등급에 색을 입히면 먼저 볼
            // 순서를 정하는 값이 판정 결과 자체보다 커 보인다.
            // 값 글자만 등급색으로 — 같은 카드의 스케일 바와 색을 맞춘다.
            { t: "검토 등급", v: a.grade ?? "—", n: a.action, vc: a.grade },
            { t: "적용범위 (AD)", v: a.ad.verdictKo, n: a.ad.methodsApplied.length + "개 방법 모두 통과" },
            {
              // 임계값은 바로 아래 줄에 네 자리로 또 나온다. 같은 수가
              // 0.55 와 0.5524 로 두 번 보이면 다른 값으로 읽힌다.
              t: "EDC 종합 판정", v: a.overallLabel, k: a.overallLabel,
              n: `예측값 ${a.overallProbability.toFixed(2)}`,
            },
            {
              // Risk Flag 는 **개수를 보지 않는다.** Pathway 반응 유무와 LBD
              // 결합 유무 두 값으로만 네 칸 표를 찾는다. 5/5 를 적어 두면
              // 개수가 등급을 가르는 것처럼 읽힌다.
              t: "Risk Flag", v: a.riskFlag.name,
              n: `Pathway ${a.nActiveNr > 0 ? "양성" : "음성"} · ` +
                 `LBD ${a.lbdPositive ? "양성" : "음성"}`,
            },
          ] : [
            { t: "검토 상태", v: customerState(a.grade), n: a.action },
            { t: "적용범위", v: a.ad.verdictKo, n: "모델이 판단할 수 있는 범위입니다" },
          ]}
        />
      )}

      {held ? (
        <div className="hold">
          <b>이 물질은 예측값을 제시하지 않습니다.</b> 모델이 학습한 화학구조
          범위를 벗어나 판단할 자격이 없습니다.
          {a.withheldReasons.map((r) => <div key={r}>· {r}</div>)}
          <div style={{ marginTop: 6 }}>
            <b>전문가 수동 검토가 필요합니다.</b> 아래 유사물질과 물질 정보를
            검토의 출발점으로 활용하십시오.
          </div>
        </div>
      ) : null}

      {a.charts && deep ? (
        <div className="row" style={{ alignItems: "center" }}>
          {/* 바로 위 검토 등급 카드와 **같은 폭**이다. 카드는 4칸 그리드라
              한 칸이 (전체 − 틈 3개) / 4 가 된다. */}
          <div className="gradebar"><Svg html={a.charts.scaleBar} /></div>
          <Note>
            임계값 · High ≥ {a.tHigh.toFixed(4)} · Medium ≥ {a.tLow.toFixed(4)} ·
            그 아래 Low.
          </Note>
        </div>
      ) : null}

      {held ? (deep ? AdTable : AdChip) : null}

      <Section label="물질 정보" hint="QPRF 1장" />
      <div className="row">
        <div style={{ flex: "0 0 310px" }}><Structure svg={i.structureSvg} /></div>
        <div className="col">
          <table className="rt">
            <tbody>
              <tr><th style={{ width: 150 }}>물질명</th>
                  <td>{i.chemicalName ?? <span className="mono">No Information</span>}</td></tr>
              <tr><th>CAS 번호</th>
                  <td>{i.cas ?? <span className="mono">No Information</span>}</td></tr>
              <tr><th>화학식 · 분자량</th><td>{i.formula} · {i.molWeight}</td></tr>
              <tr><th>SMILES</th><td className="mono">{i.smiles}</td></tr>
              <tr><th>InChIKey</th><td className="mono">{i.inchikey}</td></tr>
            </tbody>
          </table>
          <Note>입체화학 · {i.stereoDescription}</Note>
        </div>
      </div>

      {/* 학습셋 포함 여부 알림 · 화면에서는 뺀다.
          QPRF 본문(schema.py `uncertainty_sentences`)에는 그대로 남으므로
          문서에는 계속 기재된다. 되살릴 때 아래를 다시 쓴다.
      {a.uncertainty.inTrainingSet ? (
        <div className="info">
          이 물질은 <b>학습 데이터에 포함</b>되어 있습니다. 실측 Label은{" "}
          <b>{a.uncertainty.trainingActualLabel}</b>입니다.
        </div>
      ) : null}
      */}

      {deep && a.charts && (a.charts.gauges.length || a.charts.distributions.length) ? (
        <>
          <Section label="주요 디스크립터" hint="모델이 쓰는 분자기술자 · 학습셋 범위" />
          <div className="row">
            <div className="col" style={{ flex: "1 1 340px" }}>
              <Gauges items={a.charts.gauges} />
              <Note>보라색 마커는 학습셋 범위 초과를 뜻합니다.</Note>
            </div>
            <div className="col" style={{ flex: "1.2 1 360px" }}>
              {a.charts.distributions.map((d) => (
                <Svg key={d.column} html={d.svg} />
              ))}
              <Note>
                연보라 막대 = 학습셋 분포 · 검은 선 = 이 물질 ·
                빨간 점선 = 학습셋 평균
              </Note>
            </div>
          </div>
        </>
      ) : null}

      {/* 국소 기여도 · **이 분자 하나**에 대한 TreeSHAP.
          「구조 신호」의 전역 수치와 혼동하지 않도록 방법과 기준값을
          화면에 적어 둔다. */}
      {deep && a.localXai ? (
        <Fold
          label="판정 근거"
          hint={a.localXai.method}
        >
          <ContribPanel x={a.localXai} smiles={i.smiles} />
        </Fold>
      ) : null}

      {/* Endpoint 표 · **분석가·컨설턴트만 본다.**
          7종 확률이 아직 자리표시값이라 고객에게 표로 깔면 측정값으로
          읽힌다. 종합 확률·등급은 실제 모델이 낸 값이므로 고객에게는
          그쪽(검토 상태)만 남긴다. */}
      {deep ? (
        <Fold label="Endpoint별 예측 결과" hint="QPRF 3.1 · 3.2">
        <div className="row">
          <div className="col" style={{ flex: "1.55 1 420px" }}>
            <table className="rt">
              <thead>
                <tr>
                  <th style={{ width: "32%" }}>Endpoint</th>
                  <th style={{ width: "22%" }}>약어</th>
                  <th style={{ width: "15%" }}>예측</th>
                  <th style={{ width: "14%" }}>확률</th>
                  <th>정성 등급</th>
                </tr>
              </thead>
              <tbody>
                {[...a.nrEndpoints, ...a.lbdEndpoints].map((e) => (
                  <tr key={e.endpoint} className={!held && e.isActive && !e.isLbd ? "hot" : ""}>
                    <td>{e.endpoint}</td>
                    <td className="mono">{e.shorthand}</td>
                    <td>{held ? <Badge label="—" muted /> : <Badge label={e.label} />}</td>
                    <td className="num">
                      {held ? `(${e.probability.toFixed(2)})` : e.probability.toFixed(2)}
                    </td>
                    <td>{held ? <span className="mono">—</span> : e.potency}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {a.charts ? (
            <div style={{ flex: "0 0 300px" }}><Svg html={a.charts.radar} /></div>
          ) : null}
        </div>
        {held ? (
          <Note>
            적용범위 외 물질이므로 확률은 괄호 안 <b>참고값</b>으로만 표시하며
            판정 근거로 사용할 수 없습니다. Radar도 회색으로 표시합니다.
          </Note>
        ) : null}
        </Fold>
      ) : null}

      {!held && deep ? (
        <Fold label="Risk Flag" hint="Pathway × LBD 조합 · 4등급">
          <div className="row">
            <div className="col" style={{ flex: "1.5 1 380px" }}>
              <RiskMatrix pathway={a.pathwayPositive} lbd={a.lbdPositive} />
            </div>
            <div className="col">
              <b style={{ fontSize: "var(--fs-body)", color: "var(--ink)" }}>{a.riskFlag.name}</b>
              <Note>{a.riskFlag.description}</Note>
              {!a.uncertainty.riskFlagConsistent ? (
                <div className="warn">
                  두 신호가 불일치합니다. 규제 목적상 본 결과는{" "}
                  <b>불확실한 것으로 간주</b>하고 추가 검토를 권고합니다.
                </div>
              ) : null}
            </div>
          </div>
        </Fold>
      ) : null}
      {!held && deep ? AdTable : null}

      {/* 고객은 적용범위를 숫자가 아니라 한 줄로 받는다.
          보류 건은 위에서 이미 한 번 내보냈으므로 다시 내지 않는다. */}
      {!deep && !held ? AdChip : null}

      {/* 「구조 신호」는 분석가·컨설턴트 화면에서 뺀다. 수치가 학습셋
          **전역** 평균이라, 같은 자리에 이 분자의 국소 기여도를 내는
          「화학적 설명」이 생긴 뒤로는 두 숫자가 나란히 서서 헷갈리기만
          한다. 고객 화면에는 국소 기여도를 내지 않으므로 남긴다 —
          거기서는 이것이 유일한 구조 설명이다. */}
      {!deep ? (
        <Fold label="구조 신호" hint="이 물질에서 확인된 구조 특징" open>
          <StructureSignals groups={a.groups ?? []} deep={false} />
        </Fold>
      ) : null}

      {/* 고객 화면은 펴서 내놓는다. 거기 접히는 칸은 이것과 「구조 신호」
          둘뿐이라 접어서 아낄 길이가 없고, 둘 다 결과를 받치는 근거다 —
          눌러야 나오면 안 누른 사람에게는 근거가 없던 것이 된다.
          분석가·컨설턴트 화면은 칸이 여섯이라 접어 둔 채로 둔다. */}
      <Fold label="유사 구조 물질" hint="QPRF 3.3.나" open={!deep}>
      <AnalogPager analogs={a.analogs} deep={deep} />
      </Fold>

      {/* 분석가·컨설턴트에게 보여 주던 「예측 신뢰도 및 불확실성」(QPRF 3.4)
          섹션은 화면에서 뺀다. QPRF 문서에는 그대로 들어간다.
          고객에게 보여 주던 설명은 남긴다 — 고객 화면에서는 이것이 결과를
          읽는 유일한 안내다. */}
      {/* 접지 않는다. 고객 화면에서 결과를 읽는 **유일한 안내**인데, 닫아
          두면 열어 볼 생각을 한 사람만 읽는다. 정작 읽어야 할 사람은
          숫자만 보고 내려간다. */}
      {!deep ? (
        <>
          <Section label="이 결과를 어떻게 읽어야 하나" />
          <CustomerExplain
            name={i.chemicalName ?? "이 물질"}
            grade={a.grade}
            withheld={held}
            adWithin={a.ad.within}
            analogs={a.analogs}
            riskFlagConsistent={a.uncertainty.riskFlagConsistent}
          />
        </>
      ) : null}

      {!deep ? (
        <Note>
          이 판단의 근거와 방법은{" "}
          <Link href="/model" className="linkish">모델 정보</Link>에 있습니다.
        </Note>
      ) : null}

      {/* 외부 규제 자료 · **모델 밖의 판단**이다.
          학습 라벨(Tox21)은 in vitro 시험값이고 ECHA 판정은 규제기관이
          자료 전체를 보고 내린 결론이라 축이 다르다. 맞고 틀림을 재는
          자리가 아니라 이미 나와 있는 판단을 같이 놓는 자리다. */}
      <Section label="규제기관 평가" hint="외부 자료가 이 물질을 어떻게 보는가" />
      {(() => {
        const r = a.regulatory;
        const e = r?.echa ?? null;
        const p = r?.epa ?? null;
        return (
          <>
            <table className="rt">
              <thead>
                <tr>
                  <th style={{ width: "16%" }}>출처</th>
                  <th style={{ width: "30%" }}>이 물질에 대한 평가</th>
                  <th>식별 · 비고</th>
                  <th style={{ width: "16%" }}>바로가기</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td><b>ECHA</b><div className="ko">유럽 화학물질청</div></td>
                  <td>
                    {e ? (
                      e.humanHealth ? (
                        <span className={"bdg " + (e.humanHealth === "양성" ? "b-high" : "b-low")}>
                          내분비계 교란물질 {e.humanHealth}
                        </span>
                      ) : (
                        <span className="bdg b-na">결론 전 (inconclusive)</span>
                      )
                    ) : (
                      <span className="bdg b-na">목록에 없음</span>
                    )}
                    {e?.environment ? (
                      <div style={{ marginTop: 6 }}>
                        <span className="bdg b-high">환경 · 교란 우려</span>
                      </div>
                    ) : null}
                  </td>
                  <td>
                    {e ? (
                      <>
                        {e.substance}
                        <div className="mono" style={{ marginTop: 4 }}>
                          CAS {e.cas ?? "—"} · EC {e.ec || "—"} · {e.matchedBy} 대조
                        </div>
                      </>
                    ) : (
                      <span className="mono">받아 둔 평가 목록에 없음</span>
                    )}
                  </td>
                  <td>
                    <a className="linkish" target="_blank" rel="noreferrer"
                       href={r?.echaSearchUrl ?? "https://echa.europa.eu/search-for-chemicals"}>
                      ECHA 검색 ↗
                    </a>
                  </td>
                </tr>
                <tr>
                  <td><b>EPA</b><div className="ko">미국 환경보호청</div></td>
                  <td>
                    {p ? (
                      <>
                        <span className={"bdg " + (p.anyActive ? "b-high" : "b-low")}>
                          ER · AR 활성 {p.anyActive ? "보고됨" : "없음"}
                        </span>
                        {/* 활성만 보여 주면 「측정은 했는데 다 비활성」과
                            「아예 측정 안 함」이 같아 보인다. 둘 다 적는다. */}
                        <div style={{ marginTop: 6, display: "flex", flexWrap: "wrap", gap: 4 }}>
                          {p.scores.map((x) => (
                            <span className={"bdg " + (x.active ? "b-med" : "b-na")}
                                  key={x.mode}>
                              {x.label} {x.scoreKo}
                            </span>
                          ))}
                        </div>
                        {p.activeAssays?.length ? (
                          <div className="mono" style={{ marginTop: 6, fontSize: "var(--fs-xs)", color: "var(--muted)" }}>
                            {p.activeAssays.join(" · ")}
                          </div>
                        ) : null}
                      </>
                    ) : (
                      <span className="bdg b-na">목록에 없음</span>
                    )}
                  </td>
                  <td>
                    {p ? (
                      <>
                        {p.name}
                        <div className="mono" style={{ marginTop: 4 }}>
                          {p.dtxsid} · CAS {p.casrn ?? "—"} · {p.matchedBy} 대조
                        </div>
                      </>
                    ) : (
                      <span className="mono">
                        {r?.epaDtxsid ?? "식별자를 찾지 못했습니다"}
                      </span>
                    )}
                  </td>
                  <td>
                    <a className="linkish" target="_blank" rel="noreferrer"
                       href={r?.epaUrl ?? "https://comptox.epa.gov/dashboard"}>
                      CompTox 조회 ↗
                    </a>
                  </td>
                </tr>
                <tr>
                  <td><b>PubChem</b><div className="ko">미국 국립보건원 화학물질 정보</div></td>
                  <td><span className="bdg b-low">구조 조회에 사용</span></td>
                  <td className="mono">
                    {i.pubchemCid ? `CID ${i.pubchemCid}` : "구조 · 명칭 조회"}
                  </td>
                  <td>
                    <a className="linkish" target="_blank" rel="noreferrer"
                       href={r?.pubchemUrl
                         ?? "https://pubchem.ncbi.nlm.nih.gov/#query=" + encodeURIComponent(i.smiles)}>
                      PubChem 조회 ↗
                    </a>
                  </td>
                </tr>
              </tbody>
            </table>
            {e || p ? (
              <Note>
                {[e && `${e.source} · ${e.asOf}`, p && p.source]
                  .filter(Boolean).join(" · ")} 기준.{" "}
                <b>ECHA</b> 판정은 규제기관이 자료 전체를 검토해 내린 결론이라
                학습 라벨(Tox21 세포 시험값)과 기준이 다릅니다.{" "}
                <b>EPA</b> 자료는 학습 라벨과 <b>같은 Tox21 시험</b>을 집계된
                endpoint 라벨 대신 어세이 단위로 받은 것이므로, 독립 검증이 아니라
                어세이 수준에서 같은 방향인지 확인하는 대조입니다.
              </Note>
            ) : (
              <Note>
                <b>목록에 없다는 것이 안전하다는 뜻은 아닙니다.</b> 평가
                대상이 된 적이 없다는 뜻이므로, 위 링크에서 직접 확인하십시오.
              </Note>
            )}
          </>
        );
      })()}

      {/* 고객이 직접 잰 값 · 규제기관 자료와 같은 자리에 둔다. 둘 다
          **모델 밖의 판단**이고, 고객은 자기 시험 결과를 여기서 본다.
          분석가는 올리지 않는다 — 모델을 재는 기준이라 모델을 고치는
          사람이 채워 넣을 자리가 아니다.
      <MeasurementPanel
        analysisId={Number(id)}
        canAdd={tier !== "analyst"}
        modelLabel={held ? null : a.overallLabel}
      />
      */}

      {/* 컨설턴트의 일은 **보고서로 끝난다.** 분석 내역에서 이 화면까지
          왔는데 보고서를 만들려고 메뉴로 나가 물질을 다시 고르게 할
          이유가 없다. 이 판정 그대로 넘긴다. */}
      {tier === "consultant" ? (
        <>
          <Section label="다음 단계" />
          {/* 여기서는 **화면으로 넘어갈 뿐** 문서가 만들어지지 않는다.
              산출로 기록되는 것은 보고서 화면의 「보고서 생성」을 눌러
              실제로 문서를 뽑았을 때뿐이라, 이름을 갈라 둔다. */}
          <Link href={"/report/" + id} className="btn btn-p btn-wide">
            이 판정으로 보고서 작성
          </Link>
          <Note>
            Screening Report 또는 QPRF 양식을 고를 수 있습니다. 재발급은
            크레딧을 쓰지 않습니다.
          </Note>
        </>
      ) : null}

      {/* 고객은 외부 DB 를 뒤질 사람이 아니라 **켐토피아에 넘길** 사람이다. */}
      {!deep ? (
        <>
          <Section label="검토 요청 및 조치" />
          <button className="btn btn-p btn-wide" type="button"
                  onClick={() => setAsk(true)} disabled={!user}>
            켐토피아에 검토 요청하기
          </button>
          <Note>
            이 판정 결과를 근거로 담당 컨설턴트와 다음 절차를 협의합니다.
            요청은 문의로 접수되며, 답변은 마이페이지 · 문의 내역에서
            확인하실 수 있습니다.
          </Note>
        </>
      ) : null}

      {/* 분석가 전용 · 화면에 가공해 올린 값의 **원본**을 그대로 본다.
          숫자가 어디서 왔는지 되짚어야 하는 사람에게만 필요하다. */}
      {raw ? (
        <>
          <Section label="원시 값" hint="분석가 전용 · 화면 가공 전 응답" />
          <table className="rt">
            <tbody>
              {([
                ["overallProbability", a.overallProbability],
                ["t_high / t_low", `${a.tHigh} / ${a.tLow}`],
                ["grade", a.grade ?? "—"],
                ["withheld", String(a.withheld)],
                ["ad.within", String(a.ad.within)],
                ["ad.methodsApplied", a.ad.methodsApplied.join(", ") || "—"],
                ["ad.failedMethods", a.ad.failedMethods.join(", ") || "—"],
                ["nActiveNr", a.nActiveNr],
                ["pathwayPositive / lbdPositive",
                  `${a.pathwayPositive} / ${a.lbdPositive}`],
                ["riskFlag", a.riskFlag.name],
                ["isDummy", String(a.isDummy)],
              ] as Array<[string, unknown]>).map(([k, v]) => (
                <tr key={k}>
                  <td style={{ width: "34%" }} className="c">{k}</td>
                  <td className="mono">{String(v)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <Note>
            이 표는 화면에 가공해 올린 값의 원본입니다. 보고서에는 들어가지
            않습니다.
          </Note>
        </>
      ) : null}

      {/* 화면 맨 아래 버튼 줄 · 잠시 내려 둔다.
          「보고서 생성」은 컨설턴트 메뉴에 이미 있고, 「다른 물질 판정」은
          상단 메뉴의 물질 등록과 같은 곳으로 간다. 결과 화면의 마지막
          행동은 **검토 요청** 하나로 두는 편이 읽기 쉽다.
      <div className="row" style={{ marginTop: 18 }}>
        <Link href={"/report/" + id} className="btn btn-p col">보고서 생성</Link>
        <Link href="/assess" className="btn col">다른 물질 판정</Link>
      </div>
      */}

      {!deep && user ? (
        <RequestModal
          open={ask}
          onClose={() => setAsk(false)}
          user={user}
          analysisId={Number(id)}
          label={i.chemicalName ?? i.cas ?? i.smiles}
          smiles={i.smiles}
          grade={a.grade}
          withheld={held}
        />
      ) : null}

      {/* 고지는 **고객 화면에만** 둔다. 분석가·컨설턴트에게는 이미 아는
          내용이라 화면만 길어진다. */}
      {!deep ? <Disclaimer /> : null}
    </div>
  );
}

const CONTRIB_TABS = ["디스크립터", "MACCS", "Morgan"] as const;
type ContribTab = (typeof CONTRIB_TABS)[number];

/** 판정 근거 본체 · 피처 종류를 **탭으로 갈아 끼운다.**
 *
 *  셋은 같은 이야기(이 분자의 기여)를 피처 종류로만 가른 것이라 접힘
 *  구역을 늘릴 거리가 아니다. 설명 문단은 셋에 공통이므로 탭 **밖**에
 *  한 번만 둔다.
 */
function ContribPanel({ x, smiles }: { x: LocalXai; smiles: string }) {
  /* 첫 탭은 MACCS 다. 셋 중 **구조를 눈으로 보여주는 유일한 탭**이고
     「구조」 버튼도 여기에만 붙는다. 펼치자마자 말하는 내용과 보이는
     화면이 같아야 한다. 다만 이 분자에서 켜진 MACCS 비트가 없으면
     빈 칸을 첫 화면으로 둘 수 없으니 디스크립터로 연다. */
  const [tab, setTab] = useState<ContribTab>(
    x.substructures.some((v) => v.kind === "MACCS") ? "MACCS" : "디스크립터",
  );
  const [bitOpen, setBitOpen] = useState<number | null>(null);
  const scale = contribScale(x);
  const bits = (kind: "MACCS" | "Morgan") =>
    x.substructures.filter((v) => v.kind === kind);

  const rows =
    tab === "디스크립터"
      ? x.descriptors.map((d) => ({
          key: d.key,
          head: d.label,
          sub: `${d.key} · ${d.value}`,
          c: d.contribution,
        }))
      : bits(tab).map((v) => ({
          key: v.kind + v.bit,
          head: v.label || <span className="mono">{v.fragment}</span>,
          sub: `${v.kind} ${v.bit}` + (v.label && v.fragment ? ` · ${v.fragment}` : ""),
          c: v.contribution,
          // MACCS 만 버튼을 단다. Morgan 은 이미 조각 SMILES 가 줄에 적혀
          // 있고, 비트에 대응하는 구조식 정의가 따로 없다.
          aside: v.kind === "MACCS" ? (
            <button type="button" className="btn btn-xs"
                    title="이 구조가 분자의 어디인지 봅니다"
                    onClick={() => setBitOpen(v.bit)}>
              구조
            </button>
          ) : undefined,
        }));

  return (
    <>
      <p className="t-body">{x.narrative}</p>

      {/* 모델 정보 화면의 Feature 탭과 같은 세 갈래다. MACCS 와 Morgan 을
          한 줄에 섞으면 물질마다 구성이 뒤집혀 읽는 자리가 흔들린다. */}
      <div className="tabs" style={{ marginTop: 20 }}>
        {CONTRIB_TABS.map((t) => (
          <button
            key={t}
            className={tab === t ? "on" : undefined}
            onClick={() => setTab(t)}
          >
            {t}
            <span className="tabs__n">
              {t === "디스크립터" ? x.descriptors.length : bits(t).length}
            </span>
          </button>
        ))}
      </div>

      {rows.length ? (
        /* 막대 길이는 **세 탭이 같은 자**로 잰다. 탭마다 제 최대값으로
           그리면 갈아 끼울 때마다 기준이 바뀌어 비교가 안 된다. */
        <ContribRows scale={scale} items={rows} />
      ) : (
        <Note>이 분자에서 켜진 {tab} 비트가 없습니다.</Note>
      )}

      {bitOpen != null ? (
        <MaccsBitModal bit={bitOpen} smiles={smiles}
                       onClose={() => setBitOpen(null)} />
      ) : null}
    </>
  );
}

/** MACCS 비트 하나가 **이 분자의 어디인가.**
 *
 * 표에는 「6원자 고리 2개 이상」처럼 이름만 뜬다. 그게 눈앞의 구조에서
 * 어디를 말하는지가 빠져 있어서, 고객에게 설명할 때 말로 때워야 했다.
 * 비트의 구조식으로 분자를 훑어 맞는 자리를 칠해 보여 준다.
 */
function MaccsBitModal(
  { bit, smiles, onClose }:
  { bit: number; smiles: string; onClose: () => void },
) {
  const [d, setD] = useState<MaccsBit | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    api.maccsBit(bit, smiles)
      .then((r) => { if (live) setD(r); })
      .catch((e) => { if (live) setErr(e instanceof ApiError ? e.message : "불러올 수 없습니다."); });
    return () => { live = false; };
  }, [bit, smiles]);

  return (
    <div className="modal-bd" onMouseDown={(e) => {
      if (e.target === e.currentTarget) onClose();
    }}>
      <div className="modal" role="dialog" aria-label={`MACCS ${bit} 구조`}>
        <p className="modal__t">{d?.label ?? `MACCS ${bit}`}</p>
        <p className="modal__p">MACCS {bit}</p>

        {err ? <div className="err">{err}</div> : null}
        {!d && !err ? <div className="center"><span className="spin" /></div> : null}

        {d?.svg ? (
          <div className="bitsvg"><Svg html={d.svg} /></div>
        ) : null}

        {d ? (
          <table className="rt">
            <tbody>
              <tr><th style={{ width: 140 }}>이 분자에서</th>
                  <td>{d.nMatches > 0 ? `${d.nMatches}곳에 있습니다` : "찾지 못했습니다"}</td></tr>
              {d.smarts ? (
                <tr><th>구조식 (SMARTS)</th><td className="mono">{d.smarts}</td></tr>
              ) : null}
            </tbody>
          </table>
        ) : null}

        {d?.note ? <Note>{d.note}</Note> : null}

        <div className="modal-btns">
          <button className="btn" onClick={onClose}>닫기</button>
        </div>
      </div>
    </div>
  );
}

/** 두 기여도 표가 함께 쓸 자 · 양쪽을 통틀어 가장 큰 기여. */
function contribScale(x: LocalXai): number {
  return Math.max(
    ...x.descriptors.map((d) => Math.abs(d.contribution)),
    ...x.substructures.map((s) => Math.abs(s.contribution)),
    1e-9,
  );
}

/** 유사물질 한 건씩 넘겨 보기.
 *
 *  다섯 장을 세로로 쌓으면 화면이 길어지는 것보다, **서로 비교가 안 되는**
 *  것이 문제다. 한 자리에 한 장씩 갈아 끼우면 같은 칸의 값이 그대로 바뀌어
 *  무엇이 다른지 눈에 남는다.
 */
function AnalogPager(
  { analogs, deep }: { analogs: Assessment["analogs"]; deep: boolean },
) {
  const [n, setN] = useState(0);
  if (!analogs.length) return null;
  const last = analogs.length - 1;
  const at = Math.min(n, last);
  return (
    <>
      <div className="anav">
        <button
          type="button" className="anav__b" aria-label="이전 물질"
          disabled={at === 0} onClick={() => setN(at - 1)}
        >
          ‹
        </button>
        <span className="anav__n">{at + 1} / {analogs.length}</span>
        <button
          type="button" className="anav__b" aria-label="다음 물질"
          disabled={at === last} onClick={() => setN(at + 1)}
        >
          ›
        </button>
      </div>
      <AnalogCard g={analogs[at]} index={at + 1} deep={deep} />
    </>
  );
}

/** 고객에게 보이는 검토 상태 · 등급 원문(High·Medium·Low)을 쓰지 않는다.
 *  모델 점수는 유해성 확정이 아니므로 **순서를 정하는 말**로 적는다. */
function customerState(grade: string | null): string {
  if (grade === "High") return "추가 검토 후보";
  if (grade === "Medium") return "확인 권장";
  if (grade === "Low") return "우선 검토 대상 아님";
  return "—";
}
