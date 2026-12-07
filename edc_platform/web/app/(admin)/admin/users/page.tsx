"use client";

/** 관리자 · 회원 관리 · 크레딧 지급 · 권한
 *
 * 회원이 무엇을 판정했는지는 보지 않는다. 고객 물질 정보이므로 건수만 본다.
 */
import { useCallback, useEffect, useState } from "react";
import { api, ApiError } from "@/lib/api";
import type { AdminUser } from "@/lib/types";
import Link from "next/link";
import { useAuth } from "@/components/AuthProvider";
import { useToast } from "@/components/Toast";
import { Note, Section } from "@/components/ui";

const PER_PAGE = 20;

export default function AdminUsersPage() {
  const { user } = useAuth();
  const toast = useToast();
  const [items, setItems] = useState<AdminUser[] | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState<number | null>(null);
  const [amount, setAmount] = useState(10);
  const [q, setQ] = useState("");
  const [page, setPage] = useState(1);

  const load = useCallback(async () => {
    try {
      setItems((await api.adminUsers()).items);
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : "회원 목록을 불러올 수 없습니다.");
      setItems([]);
    }
  }, []);

  useEffect(() => {
    if (user?.role !== "admin") return;
    void load();
  }, [user, load]);

  if (user?.role !== "admin") return null;

  // 검색은 화면에서 거른다. 회원 수가 수천 명이 되면 서버로 옮긴다.
  const found = (items ?? []).filter((m) => {
    const t = q.trim().toLowerCase();
    if (!t) return true;
    return [m.email, m.name, m.org ?? ""].some((v) => v.toLowerCase().includes(t));
  });
  const pages = Math.max(1, Math.ceil(found.length / PER_PAGE));
  const cur = Math.min(page, pages);
  const shown = found.slice((cur - 1) * PER_PAGE, cur * PER_PAGE);

  async function grant(target: AdminUser, delta: number) {
    setErr(null);
    setBusy(target.id);
    try {
      const r = await api.adminGrantCredits(target.id, delta);
      toast(`${target.name} 크레딧 ${delta > 0 ? "+" : ""}${delta}건 · 현재 ${r.credits}건`);
      await load();
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : "크레딧을 변경하지 못했습니다.");
    } finally {
      setBusy(null);
    }
  }

  async function setRole(target: AdminUser, role: "user" | "admin") {
    setErr(null);
    setBusy(target.id);
    try {
      await api.adminSetRole(target.id, role);
      toast(`${target.name} · ${role === "admin" ? "관리자로 지정" : "관리자 해제"}`);
      await load();
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : "권한을 바꾸지 못했습니다.");
    } finally {
      setBusy(null);
    }
  }

  return (
    <>
      {err ? <div className="err">{err}</div> : null}

      <Section label="회원 관리" hint={items ? `${items.length}명` : undefined} />

      <div className="row" style={{ alignItems: "flex-end" }}>
        <div className="col">
          <label className="fl">이메일 · 이름 · 소속 검색</label>
          <input className="fi" value={q} placeholder="chemtopia · 시연"
                 onChange={(e) => { setQ(e.target.value); setPage(1); }} />
        </div>
      </div>

      <div className="row" style={{ alignItems: "flex-end" }}>
        <div style={{ flex: "0 0 180px" }}>
          <label className="fl">지급·회수 단위</label>
          <select className="fi" value={amount}
                  onChange={(e) => setAmount(Number(e.target.value))}>
            {[10, 20, 50, 100].map((n) => <option key={n} value={n}>{n}건</option>)}
          </select>
        </div>
        <Note>
          지급과 회수는 회원의 크레딧 원장에 <b>관리자 조치</b>로 남습니다.
        </Note>
      </div>

      {!items ? (
        <div className="center"><span className="spin" /> 불러오는 중</div>
      ) : (
        <>
          <table className="rt" style={{ marginTop: 12 }}>
            <thead>
              <tr>
                <th style={{ width: "22%" }}>이메일</th>
                <th style={{ width: "12%" }}>이름</th>
                <th style={{ width: "12%" }}>소속</th>
                <th style={{ width: "10%" }}>가입일</th>
                <th style={{ width: "10%" }}>판정</th>
                <th style={{ width: "9%" }}>크레딧</th>
                <th style={{ width: "13%" }}>크레딧 조정</th>
                <th>권한</th>
              </tr>
            </thead>
            <tbody>
              {shown.map((m) => (
                <tr key={m.id}>
                  <td className="mono" style={{ fontSize: "var(--fs-sm)" }}>{m.email}</td>
                  <td>{m.name}</td>
                  <td>{m.org ?? "—"}</td>
                  <td style={{ fontSize: "var(--fs-sm)" }}>{m.createdAt.slice(0, 10)}</td>
                  <td className="num">
                    {m.analyses > 0
                      ? <Link href={"/admin/users/" + m.id}>{m.analyses}건</Link>
                      : "0건"}
                  </td>
                  <td className="num">{m.credits}건</td>
                  <td>
                    <div style={{ display: "flex", gap: 4 }}>
                      <button className="btn btn-sm" disabled={busy === m.id}
                              onClick={() => void grant(m, amount)}>+{amount}</button>
                      <button className="btn btn-sm" disabled={busy === m.id}
                              onClick={() => void grant(m, -amount)}>−{amount}</button>
                    </div>
                  </td>
                  <td>
                    {m.role === "admin" ? (
                      <button
                        className="btn btn-sm"
                        disabled={busy === m.id || m.id === user.id}
                        title={m.id === user.id ? "자기 자신은 해제할 수 없습니다" : undefined}
                        onClick={() => void setRole(m, "user")}
                      >
                        관리자 해제
                      </button>
                    ) : (
                      <button className="btn btn-sm" disabled={busy === m.id}
                              onClick={() => void setRole(m, "admin")}>
                        관리자 지정
                      </button>
                    )}
                  </td>
                </tr>
              ))}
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
          {found.length === 0 ? (
            <div className="info">검색 조건에 맞는 회원이 없습니다.</div>
          ) : (
            <Note>
              {found.length}명 중 {(cur - 1) * PER_PAGE + 1}–
              {Math.min(cur * PER_PAGE, found.length)}번째
            </Note>
          )}
          <Note>
            판정 건수를 누르면 그 회원의 판정 내역을 봅니다. 고객 물질 정보이므로
            문의 대응과 과금 확인에 필요한 범위에서만 여십시오.
          </Note>
          <Note>
            자기 자신의 관리자 권한은 해제할 수 없습니다. 마지막 관리자가
            스스로를 내려 아무도 들어갈 수 없게 되는 일을 막기 위한 것입니다.
          </Note>
        </>
      )}
    </>
  );
}
