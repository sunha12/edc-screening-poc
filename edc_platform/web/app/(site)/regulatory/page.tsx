"use client";

/** 규제 대조 · 분석가 화면
 *
 * 분석가는 누구인가
 *   모델 개발자다. 역할이 **모델 개선**이므로 「얼마나 맞나」보다
 *   「무엇을 틀렸나」가 일거리다. 성능 지표는 비율을 말할 뿐
 *   다음에 볼 물질을 짚어 주지 않는다.
 *
 * 왜 ECHA 인가
 *   학습 라벨(Tox21)은 in vitro 시험 결과다. 그 축으로 다시 재면
 *   학습 데이터를 또 재는 것이 되어 새로 아는 것이 없다. ECHA 판정은
 *   **규제기관이 자료 전체를 보고 내린 결론**이라 축이 다르다.
 *
 * 세 칸으로 나눈다
 *   놓침   ECHA 양성인데 모델 음성 — 가장 먼저 볼 자리다
 *   과잉   ECHA 음성인데 모델 양성
 *   일치   같은 답
 *   그리고 ECHA 가 아직 결론을 내지 않은 건은 **대조에서 뺀다.**
 *   모르는 것을 맞혔다/틀렸다로 세지 않는다.
 */
import Link from "next/link";
import { useEffect, useState } from "react";
import { api, ApiError } from "@/lib/api";
import type { Regulatory, RegulatoryItem } from "@/lib/types";
import { useAuth } from "@/components/AuthProvider";
import { Figures, PageTitle, Section } from "@/components/ui";

type Tab = "놓침" | "과잉" | "일치" | "ECHA 실험 미측정";

export default function RegulatoryPage() {
  const { user, loading } = useAuth();
  const [d, setD] = useState<Regulatory | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>("놓침");

  useEffect(() => {
    if (!user) return;
    api.regulatory().then(setD)
      .catch((e: unknown) =>
        setErr(e instanceof ApiError ? e.message : "규제 대조 자료를 불러올 수 없습니다."));
  }, [user]);

  if (loading) return <div className="center"><span className="spin" /> 확인 중</div>;

  if (!user) {
    return (
      <>
        <PageTitle eyebrow="규제 대조" title="규제 대조" sub="로그인이 필요합니다" />
        <Link href="/login" className="btn btn-p">로그인</Link>
      </>
    );
  }

  const items = d?.items ?? [];
  const bucket = (t: Tab): RegulatoryItem[] => {
    if (t === "ECHA 실험 미측정") return items.filter((x) => x.agree === null);
    if (t === "일치") return items.filter((x) => x.agree === true);
    if (t === "놓침") return items.filter((x) => x.agree === false && x.echa === "양성");
    return items.filter((x) => x.agree === false && x.echa === "음성");
  };
  const shown = bucket(tab);

  return (
    <>
      <PageTitle
        eyebrow="Regulatory Cross-check"
        title="규제 대조"
        sub="규제기관이 결론을 낸 물질에서 모델이 반대로 답한 건을 찾습니다"
      />

      {err ? <div className="err">{err}</div> : null}

      {d?.ready ? (
        <>
          <Figures items={[
            { t: "놓침", v: String(d.missed ?? 0), n: "ECHA 양성 · 모델 음성" },
            { t: "과잉", v: String(d.over ?? 0), n: "ECHA 음성 · 모델 양성" },
            { t: "일치", v: `${d.agree ?? 0} / ${d.judged ?? 0}`, n: "ECHA 자료 기준 대조" },
            { t: "대조 불가", v: String(d.pending ?? 0), n: "ECHA 실험 미측정" },
          ]} />

          <Section label="대조 결과" hint={`판정 임계값 ${d.threshold?.toFixed(4)}`} />
          <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
            {(["놓침", "과잉", "일치", "ECHA 실험 미측정"] as Tab[]).map((t) => (
              <button key={t} type="button"
                      className={"btn btn-sm" + (tab === t ? " on" : "")}
                      onClick={() => setTab(t)}>
                {t} <span className="t-dim">{bucket(t).length}</span>
              </button>
            ))}
          </div>

          {shown.length ? (
            <table className="rt" style={{ marginTop: 12 }}>
              <thead>
                <tr>
                  <th style={{ width: "26%" }}>물질</th>
                  <th style={{ width: "11%" }}>CAS</th>
                  <th style={{ width: "11%" }}>ECHA</th>
                  <th style={{ width: "10%" }}>모델</th>
                  <th className="num" style={{ width: "9%" }}>확률</th>
                  <th style={{ width: "9%" }}>등급</th>
                  <th>SMILES</th>
                </tr>
              </thead>
              <tbody>
                {shown.map((x) => (
                  <tr key={x.cas ?? x.smiles}>
                    <td>{x.substance ?? "—"}</td>
                    <td className="mono">{x.cas ?? "—"}</td>
                    <td>
                      <span className={"bdg " + (x.echa === "양성" ? "b-high"
                        : x.echa === "음성" ? "b-low" : "b-na")}>
                        {x.echa ?? x.echaLabel ?? "—"}
                      </span>
                    </td>
                    <td>
                      <span className={"bdg " + (x.model === "양성" ? "b-high" : "b-low")}>
                        {x.model}
                      </span>
                    </td>
                    <td className="num">{x.probability.toFixed(3)}</td>
                    <td>{x.grade}</td>
                    <td className="mono mono-1">{x.smiles}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <div className="info" style={{ marginTop: 12 }}>이 구분에 해당하는 물질이 없습니다.</div>
          )}

        </>
      ) : d ? (
        <div className="warn"><b>대조할 수 없습니다.</b> {d.reason}</div>
      ) : !err ? (
        <div className="center"><span className="spin" /> 불러오는 중</div>
      ) : null}
    </>
  );
}
