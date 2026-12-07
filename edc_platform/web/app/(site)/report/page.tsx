"use client";

/** 보고서 · 판정한 물질 전부를 놓고 요청과 산출을 함께 본다.
 *
 * 전에는 이 주소가 최신 판정의 보고서 화면으로 보내 주기만 했다. 그러면
 * 컨설턴트는 **무엇이 요청됐는지** 알 길이 없었다 — 고객의 검토 요청은
 * 문의함에 쌓이고 판정 번호는 본문 글 속에 묻혀 있었다.
 *
 * 이 화면은 두 가지를 갈라 보여 준다.
 *   · 누가 원했나   고객 요청인가, 컨설턴트가 직접 만든 것인가
 *   · 만들었나      아직 안 만든 요청이 맨 위로 온다
 */
import Link from "next/link";
import { useEffect, useState } from "react";
import { api, ApiError } from "@/lib/api";
import type { ReportRequest } from "@/lib/types";
import { useAuth } from "@/components/AuthProvider";
import { GradeBadge, PageTitle } from "@/components/ui";

type Filter = "all" | "pending" | "done";

const FILTERS: Array<{ k: Filter; label: string }> = [
  { k: "pending", label: "고객 요청" },
  { k: "all", label: "분석 내역" },
  { k: "done", label: "생성 완료" },
];

/** 한 쪽에 몇 줄. 세 탭이 같은 표를 쓰므로 한 군데서 정한다. */
const PER_PAGE = 10;

const KIND_KO: Record<string, string> = {
  screening: "Screening Report",
  qprf: "QPRF",
};

export default function ReportRequestsPage() {
  const { user, loading } = useAuth();
  const [items, setItems] = useState<ReportRequest[] | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [tab, setTab] = useState<Filter>("pending");
  const [page, setPage] = useState(1);

  useEffect(() => {
    if (loading || !user || user.tier === "customer") return;
    api.reportRequests()
      .then((r) => setItems(r.items))
      .catch((e: unknown) =>
        setErr(e instanceof ApiError ? e.message : "요청 내역을 불러올 수 없습니다."));
  }, [user, loading]);

  if (loading) return <div className="center"><span className="spin" /> 확인 중</div>;

  if (!user) {
    return (
      <>
        <PageTitle title="보고서" sub="로그인이 필요합니다" />
        <Link href="/login" className="btn btn-p">로그인</Link>
      </>
    );
  }

  // 고객은 이 목록을 보지 않는다. 자기 요청은 문의 내역에서 본다.
  if (user.tier === "customer") {
    return (
      <>
        <PageTitle title="보고서" sub="보고서는 (주)켐토피아가 작성합니다" />
        <div className="info">
          판정 결과 화면의 <b>켐토피아에 검토 요청하기</b>로 요청하시면
          담당 컨설턴트가 작성합니다. 진행 상황은 마이페이지 · 문의 내역에서
          확인하실 수 있습니다.
        </div>
        <div className="row">
          <Link href="/history" className="btn btn-p">분석 내역</Link>
          <Link href="/account" className="btn">마이페이지</Link>
        </div>
      </>
    );
  }

  if (err) {
    return (
      <>
        <PageTitle title="보고서" sub="내역을 불러올 수 없습니다" />
        <div className="err">{err}</div>
      </>
    );
  }
  if (!items) {
    return <div className="center"><span className="spin" /> 요청 내역을 불러오는 중</div>;
  }

  // 세 탭이 서로 겹치지 않는다. 요청이 들어온 것, 이미 만든 것, 그리고
  // 둘 다 아닌 — 아무도 찾지 않은 판정이 분석 내역에 남는다.
  const pending = items.filter((x) => x.origin && !x.generatedAt);
  const done = items.filter((x) => x.generatedAt);
  const rest = items.filter((x) => !x.origin && !x.generatedAt);
  const list = tab === "all" ? rest : tab === "pending" ? pending : done;

  const pages = Math.max(1, Math.ceil(list.length / PER_PAGE));
  const cur = Math.min(page, pages);
  const shown = list.slice((cur - 1) * PER_PAGE, cur * PER_PAGE);

  return (
    <>
      <PageTitle
        title="보고서"
        sub="AI 스크리닝 결과를 바탕으로 보고서를 작성합니다"
      />

      {/* 목록 안에 분석 내역 탭이 이미 있어 밖으로 나가는 길을 따로 두지 않는다.
      <div className="row" style={{ marginBottom: 6 }}>
        <Link href="/assess" className="btn btn-p">물질 등록</Link>
        <Link href="/history" className="btn">분석 내역에서 고르기</Link>
      </div>
      */}

      {pending.length ? (
        <div className="warn">
          아직 만들지 않은 요청이 <b>{pending.length}건</b> 있습니다.
        </div>
      ) : null}

      <div className="tabs">
        {FILTERS.map((f) => (
          <button
            key={f.k}
            className={tab === f.k ? "on" : undefined}
            onClick={() => { setTab(f.k); setPage(1); }}
          >
            {f.label}
            <span className="tabs__n">
              {f.k === "all" ? rest.length
                : f.k === "pending" ? pending.length
                : done.length}
            </span>
          </button>
        ))}
      </div>

      {shown.length ? (
        <table className="rt">
          <thead>
            <tr>
              <th style={{ width: "13%" }}>요청</th>
              <th style={{ width: "26%" }}>물질</th>
              <th style={{ width: "10%" }}>등급</th>
              <th style={{ width: "22%" }}>요청자 · 항목</th>
              <th>산출</th>
              <th style={{ width: "11%" }} />
            </tr>
          </thead>
          <tbody>
            {shown.map((x) => (
              <tr key={x.analysisId} className={x.origin && !x.generatedAt ? "hot" : ""}>
                <td>
                  {/* 고객 요청인지 직접 작성인지가 **일의 성격**을 가른다. */}
                  {x.origin ? (
                    <span className={"bdg " + (x.origin === "customer" ? "b-med" : "b-na")}>
                      {x.origin === "customer" ? "고객 요청" : "직접 작성"}
                    </span>
                  ) : (
                    <span className="t-dim">요청 없음</span>
                  )}
                  <div className="mono" style={{ marginTop: 4, fontSize: "var(--fs-xs)" }}>
                    {x.createdAt.slice(0, 10)}
                  </div>
                </td>
                <td>
                  {x.chemicalName ?? <span className="mono">{x.smiles.slice(0, 28)}</span>}
                  {x.cas ? <div className="mono" style={{ marginTop: 4 }}>CAS {x.cas}</div> : null}
                </td>
                <td>
                  {x.withheld
                    ? <span className="bdg b-hold">판정 보류</span>
                    : <GradeBadge grade={x.grade} />}
                </td>
                <td>
                  {x.requesterName ?? <span className="t-dim">—</span>}
                  {x.note ? (
                    <div className="mono" style={{ marginTop: 4 }}>{x.note}</div>
                  ) : null}
                </td>
                <td>
                  {x.generatedAt ? (
                    <>
                      <span className="bdg b-low">
                        {KIND_KO[x.generatedKind ?? ""] ?? "생성 완료"}
                      </span>
                      <div className="mono" style={{ marginTop: 4 }}>
                        {x.generatedAt.slice(0, 10)} · {x.generatorName}
                      </div>
                    </>
                  ) : (
                    <span className={"bdg " + (x.origin ? "b-high" : "b-na")}>미생성</span>
                  )}
                </td>
                <td>
                  <Link href={"/report/" + x.analysisId} className="btn btn-sm">
                    {x.generatedAt ? "보고서 확인" : "작성"}
                  </Link>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : (
        <div className="info">
          {tab === "pending"
            ? "대기 중인 요청이 없습니다."
            : tab === "done"
            ? "아직 만든 보고서가 없습니다."
            : "요청도 보고서도 없는 판정이 없습니다."}
        </div>
      )}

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

    </>
  );
}
