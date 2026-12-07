"use client";

/** 관리자 · 회원 한 명의 판정 내역
 *
 * 고객 물질 정보다. 문의 대응과 과금 확인에 필요한 범위에서 본다.
 * 판정을 다시 돌리지 않는다 — 저장해 둔 수치만 읽어 보여 준다.
 */
import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";
import { api, ApiError } from "@/lib/api";
import type { AdminUser, AnalysisItem } from "@/lib/types";
import { useAuth } from "@/components/AuthProvider";
import { MiniHeatmap } from "@/components/charts";
import { Cards, GradeBadge, Note, Section } from "@/components/ui";

const NR5 = ["NR-ER", "NR-AR", "NR-Aromatase", "NR-AhR", "NR-PPAR-gamma"];
const SHORT = ["ER", "AR", "Aro", "AhR", "PPAR"];
const PER_PAGE = 20;

type Summary = {
  total: number; creditsUsed: number; withheld: number;
  high: number; medium: number; low: number;
};

export default function AdminUserAnalysesPage() {
  const params = useParams<{ id: string }>();
  const id = Number(params.id);
  const { user } = useAuth();

  const [target, setTarget] = useState<AdminUser | null>(null);
  const [sum, setSum] = useState<Summary | null>(null);
  const [items, setItems] = useState<AnalysisItem[] | null>(null);
  const [open, setOpen] = useState<number | null>(null);
  const [page, setPage] = useState(1);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    if (user?.role !== "admin" || !Number.isFinite(id)) return;
    api.adminUserAnalyses(id)
      .then((r) => { setTarget(r.user); setSum(r.summary); setItems(r.items); })
      .catch((e: unknown) => {
        setErr(e instanceof ApiError ? e.message : "판정 내역을 불러올 수 없습니다.");
        setItems([]);
      });
  }, [user, id]);

  if (user?.role !== "admin") return null;

  const total = items?.length ?? 0;
  const pages = Math.max(1, Math.ceil(total / PER_PAGE));
  const cur = Math.min(page, pages);
  const shown = items?.slice((cur - 1) * PER_PAGE, cur * PER_PAGE) ?? [];

  return (
    <>
      {err ? <div className="err">{err}</div> : null}

      <div className="tbar" style={{ justifyContent: "space-between" }}>
        <Link href="/admin/users" className="btn btn-sm">← 회원 목록</Link>
        {target ? (
          <span className="note" style={{ margin: 0 }}>
            {target.name} · <span className="mono">{target.email}</span>
            {target.org ? ` · ${target.org}` : ""}
          </span>
        ) : null}
      </div>

      {sum ? (
        <Cards items={[
          { t: "누적 판정", v: sum.total + "건", n: `사용 크레딧 ${sum.creditsUsed}건` },
          { t: "High", v: sum.high + "건", n: "즉시 정밀검토" },
          { t: "Medium · Low", v: `${sum.medium} · ${sum.low}`, n: "축약 검토 · 기록" },
          { t: "판정 보류", v: sum.withheld + "건", n: "적용범위 밖" },
        ]} />
      ) : null}

      <Section label="판정 내역" hint={items ? `${total}건 · 최근 200건까지` : undefined} />

      {!items ? (
        <div className="center"><span className="spin" /> 불러오는 중</div>
      ) : total === 0 ? (
        <div className="info">이 회원의 판정 기록이 없습니다.</div>
      ) : (
        <>
          <table className="rt">
            <thead>
              <tr>
                <th style={{ width: "13%" }}>판정일시</th>
                <th style={{ width: "17%" }}>물질명</th>
                <th style={{ width: "11%" }}>CAS</th>
                <th style={{ width: "9%" }}>등급</th>
                <th style={{ width: "7%" }}>확률</th>
                <th style={{ width: "14%" }}>NR 5종</th>
                <th style={{ width: "12%" }}>Risk Flag</th>
                <th>AD</th>
              </tr>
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
                    <td>
                      <button className="linkish"
                              onClick={() => setOpen(open === r.id ? null : r.id)}>
                        {r.name ?? "명칭 미확인"}
                      </button>
                      {open === r.id ? (
                        <div className="q-body">
                          <b>SMILES</b> {r.smiles}
                          {r.inchikey ? <><br /><b>InChIKey</b> {r.inchikey}</> : null}
                          <br />
                          <b>입력</b> {r.inputType} · {r.inputValue.slice(0, 60)}
                          {r.payload.ad?.reasons?.length ? (
                            <>
                              <br />
                              <b>적용범위</b> {r.payload.ad.reasons.join(" · ")}
                            </>
                          ) : null}
                          <br />
                          <b>차감 크레딧</b> {r.creditsUsed}건
                        </div>
                      ) : null}
                    </td>
                    <td>{r.cas ?? <span className="mono">—</span>}</td>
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
                  </tr>
                );
              })}
            </tbody>
          </table>

          {pages > 1 ? (
            <div className="pager">
              <button className="btn btn-sm" disabled={cur === 1}
                      onClick={() => { setPage(cur - 1); setOpen(null); }}>이전</button>
              {Array.from({ length: pages }, (_, i) => i + 1).map((n) => (
                <button key={n} className={"btn btn-sm" + (n === cur ? " on" : "")}
                        onClick={() => { setPage(n); setOpen(null); }}>{n}</button>
              ))}
              <button className="btn btn-sm" disabled={cur === pages}
                      onClick={() => { setPage(cur + 1); setOpen(null); }}>다음</button>
            </div>
          ) : null}

          <Note>
            물질명을 누르면 구조 식별자와 적용범위 판정 사유가 펼쳐집니다.
            보고서는 회원 본인 화면에서만 만듭니다. 여기서는 저장된 수치를
            읽기만 하고 모델을 다시 돌리지 않습니다.
          </Note>
        </>
      )}
    </>
  );
}
