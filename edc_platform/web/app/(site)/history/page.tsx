"use client";

/** 분석 내역 · 사용자별 판정 이력 · **층위마다 다르게 보여 준다**
 *
 * 왜 한 화면인가
 *   여기 말고 「Screening 결과」(`/brief`)가 따로 있었다. 같은 두 호출
 *   (`summary` · `analyses`)로 **같은 목록을 자르고 정렬만 바꾼** 화면이라
 *   상단 숫자가 이름만 다르고 값이 같았다 (완료 5건 = 총 판정 5건,
 *   추가 검토 후보 3 = High 3건). 목록은 하나로 합치고, 층위별로 무엇을
 *   보여 줄지로 갈랐다.
 *
 * 고객에게 내지 않는 것
 *   확률 원값 · NR 5종 · Risk Flag. 판정 결과 화면에서 고객에게 감추는
 *   것들이라 목록에서만 보이면 앞뒤가 맞지 않는다. 더구나 NR 5종과
 *   Risk Flag 는 지금 **자리표시값**이다 — 모델이 없는 숫자를 표로 깔아
 *   두면 고객은 측정값으로 읽는다.
 *
 * 고객의 정렬
 *   날짜가 아니라 **먼저 볼 순서**다. 보류 → 추가 검토 후보 → 나머지.
 *   「다음에 무엇을 하면 되는가」가 고객이 이 화면에 오는 이유다.
 *
 * 건당 과금이므로 어떤 물질을 언제 판정했는지 남아야 한다.
 * 지난 결과는 /result/[id]로 다시 열 수 있고 크레딧을 차감하지 않는다.
 */
import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { api, ApiError } from "@/lib/api";
import type { AnalysisItem, Summary } from "@/lib/types";
import { useAuth } from "@/components/AuthProvider";
import { RecentCard } from "@/components/RecentCard";
import { Donut, Legend, MiniHeatmap } from "@/components/charts";
import {
  Cards, Figures, GradeBadge, Note, PageTitle, Section,
} from "@/components/ui";

const NR5 = ["NR-ER", "NR-AR", "NR-Aromatase", "NR-AhR", "NR-PPAR-gamma"];
const SHORT = ["ER", "AR", "Aro", "AhR", "PPAR"];

/** 고객 화면 아래에 둔다. 「내 물질이 지금 어디쯤인가」를 알려 주는 안내라
 *  목록보다 먼저 나올 필요는 없지만, 지울 내용도 아니다. */
const STEPS: Array<[string, string, string]> = [
  ["1", "초기 Screening", "AI가 검토 후보를 추립니다"],
  ["2", "전문가 검토", "컨설턴트가 구조·자료·적용범위를 확인합니다"],
  ["3", "추가 증거 확보", "문헌·시험·자료 구매"],
  ["4", "결과 보고", "검토 근거와 후속 조치를 받습니다"],
];

/** 먼저 볼 순서 · 보류가 가장 앞이다 — 모델이 판단하지 못한 물질이다. */
function rank(x: AnalysisItem): number {
  if (x.withheld) return 0;
  if (x.grade === "High") return 1;
  if (x.grade === "Medium") return 2;
  if (x.grade === "Low") return 3;
  return 4;  // 등급 없음 = 음성
}

/** 고객에게 쓰는 말 · 「양성」이라고 쓰지 않는다. 모델 점수는 유해성
 *  확정이 아니므로 **검토 후보**라고 쓴다. */
function chipLabel(x: AnalysisItem): string {
  if (x.withheld) return "전문가 검토 필요";
  if (x.grade === "High") return "추가 검토 후보";
  if (x.grade === "Medium") return "확인 권장";
  if (x.grade === "Low") return "근거 확인 필요";
  return "검토 대상 아님";
}

function chipClass(x: AnalysisItem): string {
  if (x.withheld) return "b-hold";
  if (x.grade === "High") return "b-high";
  if (x.grade === "Medium") return "b-med";
  if (x.grade === "Low") return "b-low";
  return "b-na";
}

export default function HistoryPage() {
  const { user, loading } = useAuth();
  const [items, setItems] = useState<AnalysisItem[] | null>(null);
  const [sum, setSum] = useState<Summary | null>(null);
  const [grade, setGrade] = useState("");
  const [q, setQ] = useState("");
  const [perPage, setPerPage] = useState(20);
  const [page, setPage] = useState(1);
  const [err, setErr] = useState<string | null>(null);

  const load = useCallback(async () => {
    setErr(null);
    try {
      const [a, s] = await Promise.all([
        api.analyses({ limit: 200, grade: grade || undefined, q: q || undefined }),
        api.summary(),
      ]);
      setItems(a.items);
      setSum(s);
      setPage(1);
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : "내역을 불러올 수 없습니다.");
    }
  }, [grade, q]);

  useEffect(() => { if (user) void load(); }, [user, load]);

  if (loading) return <div className="center"><span className="spin" /> 확인 중</div>;
  if (!user) {
    return (
      <>
        <PageTitle eyebrow="분석 내역" title="분석 내역" sub="로그인이 필요합니다" />
        <div className="info">분석 내역은 계정에 귀속됩니다. 로그인 후 이용하십시오.</div>
        <Link href="/login" className="btn btn-p">로그인</Link>
      </>
    );
  }

  // 고객은 분석 깊이가 다르다. 확률·NR 5종·Risk Flag 를 내지 않는다.
  const deep = (user?.tier ?? "customer") !== "customer";

  const counts: Record<string, number> = sum
    ? { High: sum.high, Medium: sum.medium, Low: sum.low, "판정 보류": sum.withheld }
    : {};
  const heldPct = sum && sum.total ? (sum.withheld / sum.total) * 100 : 0;

  // 고객은 날짜가 아니라 **먼저 볼 순서**로 본다. 분석가·컨설턴트는
  // 서버가 준 순서(최신순)를 그대로 둔다 — 기록을 뒤지는 화면이다.
  const ordered = !items ? [] : deep ? items : [...items].sort(
    (a, b) => rank(a) - rank(b) || b.createdAt.localeCompare(a.createdAt));

  // 먼저 볼 세 건. 필터를 걸어도 흔들리지 않게 **정렬된 전체**에서 뽑는다.
  const recent = deep ? [] : ordered.slice(0, 3);

  const pages = Math.max(1, Math.ceil(ordered.length / perPage));
  const cur = Math.min(page, pages);
  const shown = ordered.slice((cur - 1) * perPage, cur * perPage);

  function csv() {
    if (!items?.length) return;
    const head = [
      "판정일시", "물질명", "CAS", "SMILES", "InChIKey", "등급",
      "Overall 확률", "적용범위", "Risk Flag", "NR Active 수",
    ];
    const rows = items.map((r) => [
      r.createdAt, r.name ?? "", r.cas ?? "", r.smiles, r.inchikey ?? "",
      r.withheld ? "판정 보류" : r.grade ?? "",
      r.probability ?? "", r.adWithin ? "내" : "외",
      r.riskFlag ?? "", r.nActiveNr ?? "",
    ]);
    const body = [head, ...rows]
      .map((r) => r.map((c) => `"${String(c).replace(/"/g, '""')}"`).join(","))
      .join("\r\n");
    // BOM을 붙여 Excel에서 한글이 깨지지 않게 한다
    const blob = new Blob(["﻿" + body], { type: "text/csv;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "edc_analysis_history.csv";
    a.click();
    URL.revokeObjectURL(a.href);
  }

  return (
    <>
      <PageTitle
        eyebrow={deep ? undefined : "Chemical Risk Brief"}
        title={deep ? "분석 내역" : "스크리닝 결과"}
        sub={deep
          ? "계정에 기록된 판정 이력입니다. 지난 결과를 다시 열 수 있습니다"
          : "어떤 물질을 먼저 검토해야 하는지, 다음에 무엇을 하면 되는지 확인합니다"}
      />

      {err ? <div className="err">{err}</div> : null}

      {sum ? (
        <>
          <Figures items={deep ? [
            { t: "총 판정", v: sum.total + "건", n: "전체 기간" },
            { t: "High", v: sum.high + "건", n: "즉시 정밀검토" },
            { t: "Medium · Low", v: `${sum.medium} · ${sum.low}`, n: "축약 검토 · 기록" },
            { t: "판정 보류", v: sum.withheld + "건", n: "전문가 수동 검토" },
          ] : [
            { t: "Screening 완료", v: sum.total + "건", n: "등록한 전체 물질" },
            {
              t: "추가 검토 후보", v: String(sum.high + sum.withheld),
              n: "확정 유해성이 아닙니다",
            },
            { t: "적용범위 주의", v: sum.withheld + "건", n: "모델이 판단을 보류한 물질" },
          ]} />

          {sum.total && deep ? (
            <div className="row" style={{ alignItems: "center" }}>
              <div style={{ flex: "0 0 200px" }}><Donut counts={counts} /></div>
              <div className="col">
                <Legend counts={counts} />
                <Note>
                  첫 판정 {sum.first?.slice(0, 16).replace("T", " ") ?? "—"} ·
                  최근 판정 {sum.last?.slice(0, 16).replace("T", " ") ?? "—"}
                </Note>
                <div className="warn">
                  <b>판정보류 비율 {heldPct.toFixed(1)}%</b> · 적용범위를 벗어난
                  물질은 모델이 판단하지 않으므로 전문가 검토가 필요하고{" "}
                  <b>절감 효과가 없습니다.</b> 이 비율이 높으면 대상 물질군이
                  학습 데이터와 구조적으로 멀다는 뜻입니다.
                </div>
              </div>
            </div>
          ) : null}
        </>
      ) : null}

      {sum && sum.total === 0 ? (
        <>
          <div className="info">아직 판정 기록이 없습니다.</div>
          <Link href="/assess" className="btn btn-p">첫 물질 판정하기</Link>
        </>
      ) : (
        <>
          {/* 고객은 **최근 결과 → 흐름 → 전체 목록** 순으로 읽는다.
              먼저 보는 것은 「내 물질이 어떻게 나왔나」다. 업무 흐름은 그
              결과를 받아 들고 「그래서 다음에 뭘 하나」에 답하는 자리라
              뒤에 온다. */}
          {!deep ? (
            <>
              {recent.length ? (
                <>
                  <Section label="최근 화학물질 결과"
                           hint="검토가 필요한 순서로 세 건" />
                  <div className="rcards">
                    {recent.map((x) => <RecentCard key={x.id} item={x} />)}
                  </div>
                </>
              ) : null}

              <Section label="업무 진행 흐름" />
              <div className="flow">
                {STEPS.map(([n, t, d]) => (
                  <div key={n}>
                    <div className="idx">{n}</div>
                    <b>{t}</b>
                    <p>{d}</p>
                  </div>
                ))}
              </div>
            </>
          ) : null}

          <Section label={deep ? "기록" : "전체 목록"} />
          <div className="row" style={{ alignItems: "flex-end" }}>
            <div style={{ flex: "0 0 150px" }}>
              <label className="fl">{deep ? "등급" : "상태"}</label>
              <select className="fi" value={grade} onChange={(e) => setGrade(e.target.value)}>
                <option value="">전체</option>
                <option value="High">{deep ? "High" : "추가 검토 후보"}</option>
                <option value="Medium">{deep ? "Medium" : "확인 권장"}</option>
                <option value="Low">{deep ? "Low" : "우선 검토 대상 아님"}</option>
                <option value="withheld">{deep ? "판정 보류" : "전문가 검토 필요"}</option>
              </select>
            </div>
            <div style={{ flex: "0 0 130px" }}>
              <label className="fl">페이지당</label>
              <select className="fi" value={perPage}
                      onChange={(e) => { setPerPage(Number(e.target.value)); setPage(1); }}>
                {[20, 50, 100].map((n) => <option key={n} value={n}>{n}건</option>)}
              </select>
            </div>
            <div className="col">
              <label className="fl">물질명 · CAS · SMILES 검색</label>
              <input className="fi" value={q} placeholder="Bisphenol · 80-05-7"
                     onChange={(e) => setQ(e.target.value)}
                     onKeyDown={(e) => { if (e.key === "Enter") void load(); }} />
            </div>
            <button className="btn" onClick={() => void load()}>검색</button>
            <button className="btn" onClick={csv} disabled={!items?.length}>
              CSV 내보내기
            </button>
          </div>

          {!items ? (
            <div className="center"><span className="spin" /> 불러오는 중</div>
          ) : items.length === 0 ? (
            <div className="info">조건에 맞는 기록이 없습니다.</div>
          ) : (
            <>
              <table className="rt" style={{ marginTop: 10 }}>
                <thead>
                  {deep ? (
                    <tr>
                      <th style={{ width: "11%" }}>판정일시</th>
                      <th style={{ width: "14%" }}>물질명</th>
                      <th style={{ width: "9%" }}>CAS</th>
                      <th style={{ width: "8%" }}>등급</th>
                      <th style={{ width: "7%" }}>확률</th>
                      <th style={{ width: "13%" }}>NR 5종</th>
                      <th style={{ width: "11%" }}>Risk Flag</th>
                      <th style={{ width: "5%" }}>AD</th>
                      <th>작업</th>
                    </tr>
                  ) : (
                    <tr>
                      <th style={{ width: "13%" }}>판정일시</th>
                      <th style={{ width: "22%" }}>물질명</th>
                      <th style={{ width: "12%" }}>CAS</th>
                      <th style={{ width: "20%" }}>상태</th>
                      <th>작업</th>
                    </tr>
                  )}
                </thead>
                <tbody>
                  {shown.map((r) => {
                    const probs = new Map(
                      (r.payload.endpoints ?? [])
                        .filter((e) => !e.isLbd)
                        .map((e) => [e.endpoint, e.probability]));
                    return (
                      <tr key={r.id} className={!r.withheld && r.grade === "High" ? "hot" : ""}>
                        <td>{r.createdAt.slice(5, 16).replace("T", " ")}</td>
                        <td>{r.name ?? "—"}</td>
                        <td>{r.cas ?? <span className="mono">—</span>}</td>
                        {deep ? (
                          <>
                            <td><GradeBadge grade={r.grade} withheld={r.withheld} /></td>
                            <td className="num">
                              {r.probability === null ? "—"
                                : r.withheld ? `(${r.probability.toFixed(2)})`
                                : r.probability.toFixed(2)}
                            </td>
                            <td>
                              <MiniHeatmap
                                values={NR5.map((k) => probs.get(k) ?? 0)}
                                labels={SHORT}
                                muted={r.withheld}
                              />
                            </td>
                            <td>{r.riskFlag ?? <span className="mono">—</span>}</td>
                            <td>
                              {r.adWithin
                                ? <span className="pass">내</span>
                                : <span style={{ color: "var(--hold)", fontWeight: 700 }}>외</span>}
                            </td>
                          </>
                        ) : (
                          <td>
                            <span className={"bdg " + chipClass(r)}>{chipLabel(r)}</span>
                          </td>
                        )}
                        <td>
                          <div style={{ display: "flex", gap: 5 }}>
                            <Link href={"/result/" + r.id} className="btn btn-sm">열기</Link>
                            <button
                              className="btn btn-sm"
                              onClick={async () => {
                                if (!confirm("이 기록을 삭제하시겠습니까?")) return;
                                try {
                                  await api.removeAnalysis(r.id);
                                  await load();
                                } catch (e) {
                                  setErr(e instanceof ApiError ? e.message : "삭제에 실패했습니다.");
                                }
                              }}
                            >
                              삭제
                            </button>
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
              {pages > 1 ? (
                <div className="pager">
                  <button className="btn btn-sm" disabled={cur === 1}
                          onClick={() => setPage(cur - 1)}>이전</button>
                  {Array.from({ length: pages }, (_, i) => i + 1).map((n) => (
                    <button key={n} className={"btn btn-sm" + (n === cur ? " on" : "")}
                            onClick={() => setPage(n)}>{n}</button>
                  ))}
                  <button className="btn btn-sm" disabled={cur === pages}
                          onClick={() => setPage(cur + 1)}>다음</button>
                </div>
              ) : null}
              <Note>
                {items.length}건 중 {(cur - 1) * perPage + 1}–
                {Math.min(cur * perPage, items.length)}번째 · 최근 200건까지
                조회합니다. CSV는 조회된 전체를 내려받습니다.
              </Note>
              {deep ? (
                <Note>
                  NR 5종 칸은 ER · AR · Aromatase · AhR · PPAR-γ 순서입니다.
                  붉은색이 진할수록 활성 확률이 높습니다. 판정보류 물질은 회색으로
                  표시하고 확률은 괄호 안 참고값입니다.
                </Note>
              ) : (
                <>
                  <Note>
                    위에서부터 <b>먼저 볼 순서</b>입니다. 상태는 검토 순서를
                    정하는 기준이며 유해성 확정이 아닙니다. 물질을 눌러 근거를
                    확인하고, 필요하면 검토를 요청하실 수 있습니다.
                  </Note>

                </>
              )}
            </>
          )}
        </>
      )}
    </>
  );
}
