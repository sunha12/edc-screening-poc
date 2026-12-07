"use client";

/** 마이페이지 · 사용량 · 등급별 판정 건수 */
import Link from "next/link";
import { useEffect, useState } from "react";
import { api, ApiError } from "@/lib/api";
import type { Summary } from "@/lib/types";
import { useAuth } from "@/components/AuthProvider";
import { Donut, Legend } from "@/components/charts";
import { GradeBadge, Note, Section } from "@/components/ui";

export default function UsagePage() {
  const { user } = useAuth();
  const [sum, setSum] = useState<Summary | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    if (!user) return;
    api.summary().then(setSum)
      .catch((e: unknown) =>
        setErr(e instanceof ApiError ? e.message : "사용량을 불러올 수 없습니다."));
  }, [user]);

  if (!user) return null;
  if (err) return <div className="err">{err}</div>;
  if (!sum) return <div className="center"><span className="spin" /> 불러오는 중</div>;

  if (sum.total === 0) {
    return (
      <>
        <div className="info">아직 판정 기록이 없습니다.</div>
        <Link href="/assess" className="btn btn-p">첫 물질 판정하기</Link>
      </>
    );
  }

  const pct = (n: number) => ((n / sum.total) * 100).toFixed(0) + "%";
  const counts = {
    High: sum.high, Medium: sum.medium, Low: sum.low, "판정 보류": sum.withheld,
  };

  return (
    <>
      <Section
        label="등급 분포"
        hint={`총 ${sum.total}건`}
      />
      <div className="row" style={{ alignItems: "center" }}>
        <div style={{ flex: "0 0 200px" }}><Donut counts={counts} /></div>
        <div className="col">
          <Legend counts={counts} />
          <Note>
            첫 판정 {sum.first?.slice(0, 16).replace("T", " ") ?? "—"} ·
            최근 판정 {sum.last?.slice(0, 16).replace("T", " ") ?? "—"}
          </Note>
        </div>
      </div>

      <table className="rt">
        <thead>
          <tr>
            <th style={{ width: "16%" }}>구분</th>
            <th style={{ width: "13%" }}>건수</th>
            <th style={{ width: "44%" }}>권고 행동</th>
            <th>비중</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><GradeBadge grade="High" /></td>
            <td>{sum.high}건</td>
            <td>즉시 정밀검토</td>
            <td className="num">{pct(sum.high)}</td>
          </tr>
          <tr>
            <td><GradeBadge grade="Medium" /></td>
            <td>{sum.medium}건</td>
            <td>축약 검토</td>
            <td className="num">{pct(sum.medium)}</td>
          </tr>
          <tr>
            <td><GradeBadge grade="Low" /></td>
            <td>{sum.low}건</td>
            <td>근거 확인 후 판단</td>
            <td className="num">{pct(sum.low)}</td>
          </tr>
          <tr>
            <td><GradeBadge grade={null} withheld /></td>
            <td>{sum.withheld}건</td>
            <td>전문가 수동 검토 · 절감 효과 없음</td>
            <td className="num">{pct(sum.withheld)}</td>
          </tr>
        </tbody>
      </table>
      <Note>
        물질별 기록은 <Link href="/history">분석 내역</Link>에서 봅니다.
      </Note>
    </>
  );
}
