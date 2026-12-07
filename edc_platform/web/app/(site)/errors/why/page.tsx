"use client";

/** 분석 원인 · 오분류 한 건을 **모델이 낸 것 전부와 함께** 본다.
 *
 * 왜 페이지로 옮겼나
 *   전에는 모델 진단 목록에서 「원인」을 누르면 팝업이 떴다. 거기에는
 *   판정 요약 · 국소 기여도 · 학습셋 이웃뿐이었다. 적용범위 네 관문
 *   그림도, Endpoint 표도, 디스크립터 분포도, 규제기관 평가도 없었다.
 *   그것들은 판정 결과 화면에 다 있지만 **분석가 메뉴에는 그 화면으로
 *   가는 길이 없다** — 물질 등록과 분석 내역을 빼 두었기 때문이다.
 *   결과적으로 모델을 고치는 사람이 가장 적은 정보를 보고 있었다.
 *
 *   그래서 팝업을 버리고 페이지를 세운다. 좁은 상자에 맞추느라 자르던
 *   것들을 전부 편다.
 *
 * 무엇을 싣나
 *   판정 요약 — 실측과 모델의 답을 나란히
 *   모델의 결론 — 등급 · 적용범위 · 종합 판정 · Risk Flag
 *   적용범위 네 관문 · 주요 디스크립터 분포
 *   국소 기여도(이 분자) 와 **전역 기여도(학습셋 전체)** 를 한 화면에
 *   Endpoint 별 예측 · 학습셋 이웃 · 규제기관 평가 · 원시 값
 *
 *   국소와 전역을 같이 두는 이유는 **둘을 견주어야 판단이 서기**
 *   때문이다. 이 분자에서 크게 민 피처가 학습셋 전체에서도 큰 피처인지,
 *   이 건에서만 튀는 것인지가 오분류의 성격을 가른다.
 *
 * 크레딧
 *   판정 결과를 다시 만들지만 **판정 기록을 남기지 않으므로 차감이
 *   없다.** 모델 서비스가 같은 조립 함수를 한 번 더 돌릴 뿐이다.
 */
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { Suspense, useEffect, useState } from "react";
import { api, ApiError } from "@/lib/api";
import type { ErrorDetail, GlobalXai, LocalXai } from "@/lib/types";
import { useAuth } from "@/components/AuthProvider";
import {
  AnalogCard, Badge, Cards, ContribRows, Fold, Gauges, Note, PageTitle,
  RiskMatrix, Structure, Svg,
} from "@/components/ui";

export default function Page() {
  return (
    <Suspense fallback={<div className="center"><span className="spin" /> 불러오는 중</div>}>
      <Why />
    </Suspense>
  );
}

function Why() {
  const sp = useSearchParams();
  const molId = sp.get("mol") ?? undefined;
  const smiles = sp.get("smiles") ?? undefined;
  const title = sp.get("t") ?? molId ?? smiles ?? "";

  const { user, loading } = useAuth();
  const [d, setD] = useState<ErrorDetail | null>(null);
  const [g, setG] = useState<GlobalXai | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    if (!user) return;
    api.errorDetail({ molId, smiles, full: "1" })
      .then(setD)
      .catch((e: unknown) =>
        setErr(e instanceof ApiError ? e.message : "원인을 불러올 수 없습니다."));
    // 전역 기여도는 곁가지다. 없어도 나머지는 선다.
    api.xaiGlobal().then(setG).catch(() => { /* 무시 */ });
  }, [user, molId, smiles]);

  if (loading) return <div className="center"><span className="spin" /> 확인 중</div>;
  if (!user) {
    return (
      <>
        <PageTitle title="분석 원인" sub="로그인이 필요합니다" />
        <Link href="/login" className="btn btn-p">로그인</Link>
      </>
    );
  }

  return (
    <div className="w80">
      <PageTitle eyebrow="모델 진단" title="분석 원인" sub={title} />
      <div className="row" style={{ marginBottom: 14 }}>
        <Link href="/errors" className="btn btn-sm">← 모델 진단으로</Link>
      </div>

      {err ? <div className="err">{err}</div> : null}
      {!d && !err ? (
        <div className="center"><span className="spin" /> 모델 결과를 다시 계산하는 중</div>
      ) : null}

      {d ? <Body d={d} g={g} /> : null}
    </div>
  );
}

function Body({ d, g }: { d: ErrorDetail; g: GlobalXai | null }) {
  const f = d.full;
  const x = d.localXai;
  // **어느 쪽을 볼 것인가.** 모델이 양성이라 했으면 확률을 밀어올린
  // 피처가 범인이고, 음성이라 했으면 끌어내린 피처가 범인이다.
  const up = d.predicted === "Active";
  const near = d.analogs.filter((a) => !a.isSelf);
  const nActive = near.filter((a) => a.actual === "Active").length;

  return (
    <>
      {/* ── 판정 요약 · 정답과 모델의 답을 나란히 둔다 */}
      <div className="row">
        <div style={{ flex: "0 0 300px" }}><Structure svg={d.structureSvg} /></div>
        <div className="col">
          <table className="rt">
            <tbody>
              <tr><th style={{ width: 140 }}>실측 (정답)</th>
                  <td>
                    {d.actual
                      ? <span className={"bdg " + (d.actual === "Active" ? "b-high" : "b-low")}>
                          {d.actual}
                        </span>
                      : <span className="t-dim">학습 라벨 없음</span>}
                  </td></tr>
              <tr><th>모델의 답</th>
                  <td>
                    <span className={"bdg " + (d.predicted === "Active" ? "b-high" : "b-low")}>
                      {d.predicted}
                    </span>
                    <div className="mono" style={{ marginTop: 4 }}>
                      확률 {d.probability.toFixed(4)} · 임계값 {d.threshold.toFixed(4)}
                      {d.probability >= d.threshold ? " 이상" : " 미만"}
                    </div>
                  </td></tr>
              <tr><th>적용범위</th>
                  <td>
                    <span className={"bdg " + (d.ad.within ? "b-low" : "b-med")}>
                      {d.ad.verdictKo}
                    </span>
                    {d.ad.within ? null : (
                      <div className="mono" style={{ marginTop: 4 }}>
                        탈락 · {d.ad.failedMethods.join(", ")}
                      </div>
                    )}
                  </td></tr>
              <tr><th>최근접 유사도</th>
                  <td className="mono">
                    {d.ad.maxSimilarity.toFixed(3)} · 기준{" "}
                    {d.ad.similarityThreshold.toFixed(3)}
                  </td></tr>
              {d.measuredCount != null ? (
                <tr><th>라벨 근거</th>
                    <td>
                      NR 5종 중 <b>{d.measuredCount}종 측정</b>
                      <span className="mono" style={{ marginLeft: 8 }}>
                        신뢰도 {d.labelConfidence}
                      </span>
                      {d.actual === "Inactive" && d.labelConfidence !== "High" ? (
                        <div className="mono" style={{ marginTop: 4 }}>
                          재지 않은 endpoint 가 양성이었을 수 있습니다
                        </div>
                      ) : null}
                    </td></tr>
              ) : null}
              <tr><th>이웃 라벨</th>
                  <td>
                    학습셋 최근접 {near.length}건 중 실측 Active <b>{nActive}건</b>
                    {near.length && nActive === 0 ? (
                      <div className="mono" style={{ marginTop: 4 }}>
                        주변이 전부 음성입니다
                      </div>
                    ) : null}
                  </td></tr>
              <tr><th>식별</th>
                  <td className="mono" style={{ wordBreak: "break-all" }}>
                    {d.molId ? `mol_id ${d.molId} · ` : ""}
                    {d.inchikey || "InChIKey 없음"}
                    <div style={{ marginTop: 4 }}>{d.smiles}</div>
                  </td></tr>
            </tbody>
          </table>
        </div>
      </div>

      {/* ── 모델의 결론 · 판정 결과 화면과 같은 카드를 그대로 쓴다 */}
      {f ? (
        <>
          <Fold label="모델의 결론" open>
          <Cards
            accent={f.withheld ? "판정 보류" : f.grade}
            items={[
              { t: "검토 등급", v: f.withheld ? "판정 보류" : (f.grade ?? "—"),
                n: f.action, vc: f.grade },
              { t: "적용범위 (AD)", v: f.ad.verdictKo,
                n: f.ad.within
                  ? f.ad.methodsApplied.length + "개 방법 모두 통과"
                  : "탈락 · " + f.ad.failedMethods.join(", ") },
              { t: "EDC 종합 판정", v: f.overallLabel, k: f.overallLabel,
                n: `예측값 ${f.overallProbability.toFixed(4)}` },
              { t: "Risk Flag", v: f.riskFlag.name,
                n: `Pathway ${f.nActiveNr > 0 ? "양성" : "음성"} · ` +
                   `LBD ${f.lbdPositive ? "양성" : "음성"}` },
            ]}
          />
          {f.charts ? (
            <div className="row" style={{ alignItems: "center" }}>
              <div className="gradebar"><Svg html={f.charts.scaleBar} /></div>
              <Note>
                등급 경계 · High ≥ {f.tHigh.toFixed(4)} ·
                Medium ≥ {f.tLow.toFixed(4)} · 그 아래 Low. 양성 중 상위 20% ·
                50% 자리이고, 음성에는 등급을 매기지 않는다.
              </Note>
            </div>
          ) : null}
          </Fold>
        </>
      ) : null}

      {/* ── 적용범위 네 관문 · 어디서 떨어졌는지 그림으로 */}
      {f?.charts ? (
        <>
          <Fold label="적용범위 판정" open>
          <div className="adp">
            {([
              ["분자기술자 영역", "12개 값의 학습 자료 범위 포함 여부",
               f.charts.adDescriptors, f.ad.descriptorRangeOk],
              ["구조 단편 영역", "구조 조각의 학습 자료 포함 여부",
               f.charts.adFragments, f.ad.fragmentsCovered],
              ["구조 유사도", "가장 닮은 학습 물질과의 Tanimoto 거리",
               f.charts.adSimilarity, f.ad.maxSimilarity >= f.ad.similarityThreshold],
              ["Leverage", "학습 분포 중심에서의 거리",
               f.charts.adLeverage,
               f.ad.leverage == null || f.ad.leverageThreshold == null
                 || f.ad.leverage <= f.ad.leverageThreshold],
            ] as Array<[string, string, string | undefined, boolean]>)
              .filter(([, , svg]) => svg)
              .map(([t, sub, svg, pass]) => (
                <section key={t} className={"adp__c" + (pass ? "" : " bad")}>
                  <header>
                    <b>{t}</b>
                    <span className={"adp__v " + (pass ? "adp__v--ok" : "adp__v--no")}>
                      {pass ? "통과" : "탈락"}
                    </span>
                  </header>
                  <p className="adp__s">{sub}</p>
                  <Svg html={svg as string} />
                </section>
              ))}
          </div>
          {f.ad.outOfRange.length ? (
            <p className="adp__x">범위 밖 · {f.ad.outOfRange.join(", ")}</p>
          ) : null}
          </Fold>
        </>
      ) : null}

      {/* ── 주요 디스크립터 · 이 물질 값이 학습 범위의 어디인가 */}
      {f?.charts && (f.charts.gauges.length || f.charts.distributions.length) ? (
        <>
          <Fold label="주요 디스크립터" hint="모델이 쓰는 분자기술자 · 학습셋 범위" open>
          <div className="row">
            <div className="col" style={{ flex: "1 1 340px" }}>
              <Gauges items={f.charts.gauges} />
              <Note>보라색 마커는 학습셋 범위 초과를 뜻합니다.</Note>
            </div>
            <div className="col" style={{ flex: "1.2 1 360px" }}>
              {f.charts.distributions.map((x2) => (
                <Svg key={x2.column} html={x2.svg} />
              ))}
              <Note>
                연보라 막대 = 학습셋 분포 · 검은 선 = 이 물질 ·
                빨간 점선 = 학습셋 평균
              </Note>
            </div>
          </div>
          </Fold>
        </>
      ) : null}

      {/* ── 국소 기여도 · 이 분자 하나에 대한 TreeSHAP */}
      {x ? (
        <>
          <Fold
            label={up ? "확률을 끌어올린 피처 (Local SHAP)"
                   : "확률을 끌어내린 피처 (Local SHAP)"}
            hint={x.method}
            open
          >
          <Note className="note-top">{x.narrative}</Note>
          <ContribPager x={x} up={up} />
          </Fold>
        </>
      ) : null}

      {/* ── 전역 기여도 · 같은 화면에서 견준다.
             이 분자에서 큰 피처가 학습셋 전체에서도 큰 피처인지,
             이 건에서만 튀는 것인지가 오분류의 성격을 가른다. */}
      {g ? (
        <>
          <Fold label="전역 기여도 (Global SHAP)" open>
          <div className="row">
            <div className="col" style={{ flex: "1 1 300px" }}>
              <table className="rt">
                <thead><tr><th>블록</th><th>피처 수</th><th>일의 비중</th></tr></thead>
                <tbody>
                  {g.블록.map((b) => (
                    <tr key={b.블록}>
                      <td>{b.블록}</td>
                      <td className="num">{b["피처 수"]}</td>
                      <td className="num">{(b["일의 비중"] * 100).toFixed(1)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="col" style={{ flex: "1.3 1 360px" }}>
              <table className="rt">
                <thead>
                  <tr><th>상위 피처</th><th style={{ width: "22%" }}>블록</th>
                      <th style={{ width: "22%" }}>평균 |기여|</th></tr>
                </thead>
                <tbody>
                  {g.상위피처.slice(0, 10).map((r) => (
                    <tr key={r.피처}>
                      <td className="mono">{r.피처}</td>
                      <td>{r.블록}</td>
                      <td className="num">{r["평균 |기여|"].toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <Note>
                학습셋 Train 전체의 TreeSHAP 상위 10. 전체 25위까지는{" "}
                <Link href="/xai" className="linkish">피처 기여도</Link> 화면에 있습니다.
              </Note>
            </div>
          </div>
          </Fold>
        </>
      ) : null}

      {/* ── Endpoint 별 예측 · Risk Flag */}
      {f ? (
        <>
          <Fold label="Endpoint별 예측 결과" hint="QPRF 3.1 · 3.2" open>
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
                  {[...f.nrEndpoints, ...f.lbdEndpoints].map((e) => (
                    <tr key={e.endpoint} className={e.isActive && !e.isLbd ? "hot" : ""}>
                      <td>{e.endpoint}</td>
                      <td className="mono">{e.shorthand}</td>
                      <td><Badge label={e.label} /></td>
                      <td className="num">{e.probability.toFixed(2)}</td>
                      <td>{e.potency}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {f.charts ? (
              <div style={{ flex: "0 0 300px" }}><Svg html={f.charts.radar} /></div>
            ) : null}
          </div>
          {f.endpointsDummy ? (
            <Note>
              Endpoint 7종은 <b>모델 미구축 상태의 자리표시값</b>입니다. 판단에
              쓰지 마십시오.
            </Note>
          ) : null}

          </Fold>

          <Fold label="Risk Flag" hint="Pathway × LBD 조합 · 4등급" open>
          <div className="row">
            <div className="col" style={{ flex: "1.5 1 380px" }}>
              <RiskMatrix pathway={f.pathwayPositive} lbd={f.lbdPositive} />
            </div>
            <div className="col">
              <b style={{ fontSize: "var(--fs-body)", color: "var(--ink)" }}>
                {f.riskFlag.name}
              </b>
              <Note>{f.riskFlag.description}</Note>
            </div>
          </div>
          </Fold>
        </>
      ) : null}

      {/* ── 학습셋 이웃 */}
      <Fold label="학습셋 이웃" hint="이 분자 주변이 어떤 라벨을 달고 있나" open>
        {near.map((a, i) => <AnalogCard key={a.smiles + i} g={a} index={i + 1} />)}
      </Fold>

      {/* ── 원시 값 · 판정 결과 화면의 분석가 전용 표를 그대로 */}
      {f ? (
        <>
          <Fold label="원시 값" hint="분석가 전용 · 화면 가공 전 응답" open>
          <table className="rt">
            <tbody>
              {([
                ["overallProbability", f.overallProbability],
                ["t_high / t_low", `${f.tHigh} / ${f.tLow}`],
                ["grade", f.grade ?? "—"],
                ["withheld", String(f.withheld)],
                ["ad.within", String(f.ad.within)],
                ["ad.methodsApplied", f.ad.methodsApplied.join(", ") || "—"],
                ["ad.failedMethods", f.ad.failedMethods.join(", ") || "—"],
                ["nActiveNr", f.nActiveNr],
                ["pathwayPositive / lbdPositive",
                  `${f.pathwayPositive} / ${f.lbdPositive}`],
                ["riskFlag", f.riskFlag.name],
                ["isDummy", String(f.isDummy)],
              ] as Array<[string, unknown]>).map(([k, v]) => (
                <tr key={k}>
                  <td style={{ width: "34%" }} className="c">{k}</td>
                  <td className="mono">{String(v)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          </Fold>
        </>
      ) : null}
    </>
  );
}

/** 기여도 세 갈래 · 한 자리에 한 갈래씩 갈아 끼운다.
 *
 *  디스크립터와 부분구조를 한 목록에 섞으면 물질마다 구성이 뒤집혀
 *  읽는 자리가 흔들린다.
 */
function ContribPager({ x, up }: { x: LocalXai; up: boolean }) {
  const [n, setN] = useState(0);

  const bits = (kind: "MACCS" | "Morgan") =>
    x.substructures.filter((v) => v.kind === kind).map((v) => ({
      key: v.kind + v.bit,
      head: v.label || v.fragment,
      sub: `${v.kind} ${v.bit}` + (v.label && v.fragment ? ` · ${v.fragment}` : ""),
      c: v.contribution,
    }));

  const groups: Array<{
    name: string; rows: Array<{ key: string; head: string; sub: string; c: number }>;
  }> = [
    {
      name: "디스크립터",
      rows: x.descriptors.map((v) => ({
        key: v.key, head: v.label, sub: `${v.key} · ${v.value}`, c: v.contribution,
      })),
    },
    { name: "MACCS", rows: bits("MACCS") },
    { name: "Morgan", rows: bits("Morgan") },
  ];

  const at = Math.min(n, groups.length - 1);
  const grp = groups[at];
  // 페이지라 자리가 넉넉하다. 팝업에서 여덟 줄로 자르던 것을 열두 줄로 늘린다.
  const rows = [...grp.rows]
    .sort((a, b) => (up ? b.c - a.c : a.c - b.c))
    .slice(0, 12);

  return (
    <>
      <div className="anav">
        <button type="button" className="anav__b" aria-label="이전 갈래"
                disabled={at === 0} onClick={() => setN(at - 1)}>‹</button>
        <span className="anav__n" style={{ minWidth: 110 }}>
          {grp.name} · {grp.rows.length}
        </span>
        <button type="button" className="anav__b" aria-label="다음 갈래"
                disabled={at === groups.length - 1} onClick={() => setN(at + 1)}>›</button>
      </div>
      {rows.length ? <ContribRows items={rows} />
        : <Note>이 분자에서 켜진 {grp.name} 비트가 없습니다.</Note>}
    </>
  );
}
