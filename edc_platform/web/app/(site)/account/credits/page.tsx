"use client";

/** 마이페이지 · 크레딧 내역 · 잔액 · 충전 · 원장
 *
 * 과금 대상은 **고객뿐**이다. 분석가·컨설턴트·관리자는 메뉴에서 이 항목이
 * 빠지지만, 주소를 직접 치면 들어올 수 있으므로 여기서도 막는다 — 메뉴만
 * 감추고 화면을 열어 두면 잔액 0건이 제약처럼 읽힌다.
 */
import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { api, ApiError } from "@/lib/api";
import type { Summary } from "@/lib/types";
import { useAuth } from "@/components/AuthProvider";
import { Cards, Note, Section } from "@/components/ui";

type LedgerRow = {
  createdAt: string; delta: number; reason: string; refId: number | null;
};

export default function CreditsPage() {
  const { user, setUser } = useAuth();
  const [sum, setSum] = useState<Summary | null>(null);
  const [ledger, setLedger] = useState<LedgerRow[] | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const load = useCallback(async () => {
    try {
      const [s, l] = await Promise.all([api.summary(), api.ledger()]);
      setSum(s);
      setLedger(l.items);
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : "내역을 불러올 수 없습니다.");
      setLedger([]);
    }
  }, []);

  useEffect(() => { if (user) void load(); }, [user, load]);

  if (!user) return null;

  if (user.billable === false) {
    return (
      <>
        <Section label="크레딧" />
        <div className="info">
          <b>내부 사용 계정입니다.</b> 크레딧 제한 없이 판정을 실행할 수
          있으며 차감 기록도 남지 않습니다. 판정 건수는{" "}
          <Link href="/account/usage" className="linkish">사용량</Link>에서
          보실 수 있습니다.
        </div>
      </>
    );
  }

  async function topup(amount: number) {
    if (!user) return;
    setErr(null);
    setBusy(true);
    try {
      const r = await api.topup(amount);
      setUser({ ...user, credits: r.credits });
      await load();
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : "충전에 실패했습니다.");
    } finally {
      setBusy(false);
    }
  }

  const charged = ledger?.filter((r) => r.delta > 0)
    .reduce((s, r) => s + r.delta, 0) ?? 0;

  return (
    <>
      {err ? <div className="err">{err}</div> : null}

      <Cards items={[
        { t: "잔여 크레딧", v: user.credits + "건", n: "판정 1건 = 크레딧 1개" },
        { t: "사용", v: (sum?.creditsUsed ?? 0) + "건", n: `판정 ${sum?.total ?? 0}건` },
        { t: "지급 · 충전", v: charged + "건", n: "시연 지급 포함" },
      ]} />

      <Section label="충전" />
      <div className="warn">
        <b>결제는 연동되지 않았습니다.</b> 아래 버튼은 시연용으로 크레딧을 즉시
        지급합니다. 실서비스에서는 결제 게이트웨이를 거쳐야 하며, 단가는
        켐토피아의 검토 시간·비용 정보를 반영해 산정할 예정입니다.
      </div>
      <div className="row">
        {[10, 50, 200].map((n) => (
          <button key={n} className="btn col" disabled={busy}
                  onClick={() => void topup(n)}>
            {n}건 충전 (시연)
          </button>
        ))}
      </div>

      <Section label="원장" hint="차감과 지급 내역" />
      {!ledger ? (
        <div className="center"><span className="spin" /> 불러오는 중</div>
      ) : ledger.length === 0 ? (
        <div className="info">원장 기록이 없습니다.</div>
      ) : (
        <>
          <table className="rt">
            <thead>
              <tr>
                <th style={{ width: "24%" }}>일시</th>
                <th style={{ width: "12%" }}>변동</th>
                <th style={{ width: "36%" }}>사유</th>
                <th>참조</th>
              </tr>
            </thead>
            <tbody>
              {ledger.map((r, i) => (
                <tr key={i}>
                  <td>{r.createdAt.replace("T", " ")}</td>
                  <td className="num">
                    <span className={r.delta < 0 ? "fail" : "pass"}>
                      {r.delta > 0 ? "+" : ""}{r.delta}
                    </span>
                  </td>
                  <td>{r.reason}</td>
                  <td>
                    {r.refId
                      ? <Link href={"/result/" + r.refId} className="mono">#{r.refId}</Link>
                      : <span className="mono">—</span>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <Note>
            참조 번호를 누르면 해당 판정 결과가 열립니다. 재조회는 크레딧을
            차감하지 않습니다. 기록을 삭제한 건은 참조가 끊어져 — 로 표시됩니다.
          </Note>
        </>
      )}
    </>
  );
}
