"use client";

/** 관리자 · 운영 현황 */
import Link from "next/link";
import { useEffect, useState } from "react";
import { api, ApiError } from "@/lib/api";
import type { AdminOverview } from "@/lib/types";
import { useAuth } from "@/components/AuthProvider";
import { Donut, Legend } from "@/components/charts";
import {
  Cards, Figures, Note, Section,
} from "@/components/ui";

export default function AdminHome() {
  const { user } = useAuth();
  const [ov, setOv] = useState<AdminOverview | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    if (user?.role !== "admin") return;
    api.adminOverview().then(setOv)
      .catch((e: unknown) =>
        setErr(e instanceof ApiError ? e.message : "현황을 불러올 수 없습니다."));
  }, [user]);

  if (user?.role !== "admin") return null;
  if (err) return <div className="err">{err}</div>;
  if (!ov) return <div className="center"><span className="spin" /> 불러오는 중</div>;

  const counts: Record<string, number> = {};
  for (const g of ov.grades) counts[g.g] = g.n;
  const maxDaily = Math.max(1, ...ov.daily.map((d) => d.n));

  return (
    <>
      <Figures items={[
        { t: "회원", v: ov.users + "명", n: `관리자 ${ov.admins}명` },
        { t: "누적 판정", v: ov.analyses + "건", n: `판정보류 ${ov.withheld}건` },
        { t: "사용 크레딧", v: ov.creditsUsed + "건", n: `잔여 합계 ${ov.creditsLeft}건` },
        {
          t: "미처리 문의", v: ov.inquiriesOpen + "건",
          n: `전체 ${ov.inquiriesAll}건`,
        },
      ]} />

      <Section label="등급 분포" hint="전체 회원 합계" />
      {ov.analyses === 0 ? (
        <div className="info">판정 기록이 없습니다.</div>
      ) : (
        <div className="row" style={{ alignItems: "center" }}>
          <div style={{ flex: "0 0 190px" }}><Donut counts={counts} /></div>
          <div className="col"><Legend counts={counts} /></div>
        </div>
      )}

      <Section label="일별 판정" hint="최근 14일" />
      {ov.daily.length === 0 ? (
        <div className="info">판정 기록이 없습니다.</div>
      ) : (
        <table className="rt">
          <thead>
            <tr>
              <th style={{ width: "20%" }}>날짜</th>
              <th style={{ width: "12%" }}>건수</th>
              <th>분포</th>
            </tr>
          </thead>
          <tbody>
            {ov.daily.map((d) => (
              <tr key={d.d}>
                <td>{d.d}</td>
                <td className="num">{d.n}</td>
                <td>
                  <span className="bar" style={{ width: `${(d.n / maxDaily) * 100}%` }} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      <Section label="판정이 많은 회원" hint="상위 5명" />
      <table className="rt">
        <thead>
          <tr>
            <th style={{ width: "26%" }}>이메일</th>
            <th style={{ width: "16%" }}>이름</th>
            <th style={{ width: "24%" }}>소속</th>
            <th style={{ width: "12%" }}>판정</th>
            <th>잔여 크레딧</th>
          </tr>
        </thead>
        <tbody>
          {ov.topUsers.map((u) => (
            <tr key={u.id}>
              <td className="mono">{u.email}</td>
              <td>{u.name}</td>
              <td>{u.org ?? "—"}</td>
              <td className="num">
                {u.n > 0 ? <Link href={"/admin/users/" + u.id}>{u.n}건</Link> : "0건"}
              </td>
              <td className="num">{u.credits}건</td>
            </tr>
          ))}
        </tbody>
      </table>
      <Note>
        판정 건수를 누르면 그 회원의 판정 내역을 봅니다. 고객 물질 정보이므로
        문의 대응과 과금 확인에 필요한 범위에서만 여십시오.
      </Note>
    </>
  );
}
