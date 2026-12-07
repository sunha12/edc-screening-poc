"use client";

/** 검토 대기함 · 컨설턴트의 **첫 화면**
 *
 * 왜 여기가 첫 화면인가
 *   컨설턴트가 로그인해서 가장 먼저 알아야 할 것은 서비스 소개가 아니라
 *   **오늘 무엇을 먼저 볼지**다. 들어오자마자 줄 세운 목록이 나온다.
 *
 * 우선순위
 *   두 축을 교차시킨다 — 위험 신호 × 적용범위. 둘 다 걸린 물질이 맨 위다.
 *   위험해 보이는데 모델이 판단할 자격이 없는 경우라 사람이 봐야 할 이유가
 *   가장 크다. 분류는 서버에서 한다(`routes/queue.ts`) — 화면마다 다르게
 *   세면 같은 물질이 다른 등급으로 보인다.
 */
import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { api, ApiError } from "@/lib/api";
import { BUCKETS, type Bucket, type QueueResult } from "@/lib/types";
import { useAuth } from "@/components/AuthProvider";
import { Figures, GradeBadge, Note, PageTitle, Section } from "@/components/ui";

const FILTERS: Array<Bucket | "전체"> = ["전체", ...BUCKETS];

export default function QueuePage() {
  const { user, loading } = useAuth();
  const [data, setData] = useState<QueueResult | null>(null);
  const [filter, setFilter] = useState<Bucket | "전체">("전체");
  const [err, setErr] = useState<string | null>(null);

  const load = useCallback((b: Bucket | "전체") => {
    setErr(null);
    api.queue(b)
      .then(setData)
      .catch((e: unknown) =>
        setErr(e instanceof ApiError ? e.message : "대기함을 불러올 수 없습니다."));
  }, []);

  useEffect(() => { if (user) load(filter); }, [user, filter, load]);

  if (loading) return <div className="center"><span className="spin" /> 확인 중</div>;

  if (!user) {
    return (
      <>
        <PageTitle eyebrow="검토 대기함" title="검토 대기함" sub="로그인이 필요합니다" />
        <Link href="/login" className="btn btn-p">로그인</Link>
      </>
    );
  }

  return (
    <>
      <PageTitle
        eyebrow="Screening Operations"
        title="검토 대기함"
        sub="위험 신호와 적용범위를 함께 보고 검토 순서를 정합니다"
      />

      {err ? <div className="err">{err}</div> : null}

      {data ? (
        <>
          <Figures items={[
            { t: "검토 대상", v: data.total.toLocaleString(), n: "등록된 전체 판정" },
            { t: "위험 신호", v: String(data.positive), n: "High 등급 또는 확률 0.5 이상" },
            { t: "적용범위 밖", v: String(data.outside), n: "판정 보류 · AD 외부" },
            { t: "중첩", v: String(data.overlap), n: "둘 다 걸린 것 · 최우선" },
          ]} />

          <Section
            label="업무 우선순위"
            hint="검토 순서를 정하는 운영 규칙입니다 · 규제 등급이 아닙니다"
          />

          <div className="qfilter">
            {FILTERS.map((f) => (
              <button
                key={f}
                className={"btn btn-sm" + (filter === f ? " btn-p" : "")}
                onClick={() => setFilter(f)}
              >
                {f}
                {f !== "전체" ? (
                  <span className="qfilter__n">{data.counts[f] ?? 0}</span>
                ) : null}
              </button>
            ))}
          </div>

          {data.items.length ? (
            <table className="rt">
              <thead>
                <tr>
                  <th style={{ width: "22%" }}>물질</th>
                  <th style={{ width: "17%" }}>검토 구분</th>
                  <th className="num" style={{ width: "10%" }}>확률</th>
                  <th style={{ width: "11%" }}>등급</th>
                  <th style={{ width: "11%" }}>적용범위</th>
                  <th>등록</th>
                  <th style={{ width: "9%" }} />
                </tr>
              </thead>
              <tbody>
                {data.items.map((it) => (
                  <tr key={it.id}>
                    <td>
                      <b>{it.name ?? it.cas ?? "이름 없음"}</b>
                      <div className="mono mono-1">{it.smiles}</div>
                    </td>
                    <td><span className={"bdg " + bucketClass(it.bucket)}>{it.bucket}</span></td>
                    <td className="num">{it.probability?.toFixed(3) ?? "—"}</td>
                    <td><GradeBadge grade={it.grade} withheld={it.withheld} /></td>
                    <td>
                      <span className={"bdg " + (it.adWithin ? "b-low" : "b-med")}>
                        {it.adWithin ? "범위 안" : "범위 밖"}
                      </span>
                    </td>
                    <td className="c">
                      {it.owner}
                      {it.org ? <span className="clip"> · {it.org}</span> : null}
                    </td>
                    <td className="num">
                      <Link href={`/result/${it.id}`} className="linkish">근거 보기</Link>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <div className="info">이 구분에 해당하는 물질이 없습니다.</div>
          )}

          <Note>
            구분은 <b>위험 신호</b>(High 등급 또는 확률 0.5 이상)와{" "}
            <b>적용범위</b>(판정 보류 · AD 외부) 두 축을 교차시킨 것입니다. 둘 다
            걸린 물질을 맨 위에 둡니다 — 위험해 보이는데 모델이 판단할 자격이
            없는 경우라 사람이 봐야 할 이유가 가장 큽니다.
          </Note>
        </>
      ) : !err ? (
        <div className="center"><span className="spin" /> 불러오는 중</div>
      ) : null}
    </>
  );
}

function bucketClass(b: Bucket): string {
  if (b === "위험 · 적용범위 밖") return "b-high";
  if (b === "적용범위 밖") return "b-hold";
  if (b === "위험 신호") return "b-med";
  return "b-na";
}
