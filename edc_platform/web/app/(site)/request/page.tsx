"use client";

/** 검토 요청 · 고객이 컨설턴트에게 다음 절차를 요청한다.
 *
 * 왜 문의로 보내나
 *   참고한 PoC 는 요청서를 `.txt` 로 내려받게 해 두고 "실제 전송되지 않음"
 *   이라고 적었다. 우리는 **문의 테이블이 이미 있으므로 실제로 접수**한다.
 *   내려받은 파일은 아무에게도 가지 않지만, 접수된 문의는 관리자 콘솔에
 *   쌓이고 답변이 돌아온다.
 *
 * 물질은 **들고 온다**
 *   검토 요청은 언제나 "이 물질에 대해" 하는 일이다. 판정 결과에서
 *   `?from=<판정번호>` 로 넘어오면 그 물질로 고정하고 드롭다운을 없앤다.
 *   메뉴에서 맨몸으로 들어온 경우에만 목록에서 고르게 한다 —
 *   그 경로는 남겨 두되 권하지 않는다.
 */
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { Suspense, useEffect, useState } from "react";
import { api, ApiError } from "@/lib/api";
import type { AnalysisItem } from "@/lib/types";
import { useAuth } from "@/components/AuthProvider";
import { Note, PageTitle, Section } from "@/components/ui";

const KINDS = [
  "추가 문헌·시험자료 검토",
  "전문가 상세 검토",
  "기존 규제정보 확인",
  "고객 보고서 요청",
] as const;

export default function RequestPage() {
  return (
    <Suspense fallback={<div className="center"><span className="spin" /> 확인 중</div>}>
      <RequestForm />
    </Suspense>
  );
}

function RequestForm() {
  const { user, loading } = useAuth();
  const from = useSearchParams().get("from");
  const [items, setItems] = useState<AnalysisItem[]>([]);
  const [molId, setMolId] = useState<string>(from ?? "");
  const [kind, setKind] = useState<string>(KINDS[0]);
  const [memo, setMemo] = useState("");
  const [busy, setBusy] = useState(false);
  const [done, setDone] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    if (!user) return;
    api.analyses({ limit: 100 })
      .then((r) => {
        setItems(r.items);
        if (!from && r.items[0]) setMolId(String(r.items[0].id));
      })
      .catch(() => {});
  }, [user, from]);

  if (loading) return <div className="center"><span className="spin" /> 확인 중</div>;

  if (!user) {
    return (
      <>
        <PageTitle eyebrow="검토 요청" title="검토 요청" sub="로그인이 필요합니다" />
        <Link href="/login" className="btn btn-p">로그인</Link>
      </>
    );
  }

  const picked = items.find((x) => String(x.id) === molId);
  const label = picked
    ? (picked.name ?? picked.cas ?? picked.inputValue)
    : "선택한 물질 없음";

  if (done) {
    return (
      <>
        <PageTitle eyebrow="검토 요청" title="검토 요청" sub="접수되었습니다" />
        <div className="ok">
          요청이 접수되었습니다. 담당 컨설턴트가 확인한 뒤 답변을 남기면
          마이페이지 · 문의 내역에서 보실 수 있습니다.
        </div>
        <div className="row">
          <Link href="/account/inquiries" className="btn btn-p">문의 내역 보기</Link>
          <Link href="/history" className="btn">분석 내역으로</Link>
        </div>
      </>
    );
  }

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!user) return;
    setErr(null);
    setBusy(true);
    try {
      await api.inquiry({
        kind: "보고서 문의",
        email: user.email,
        name: user.name,
        org: user.org ?? undefined,
        subject: `[검토 요청] ${kind} · ${label}`,
        body:
          `요청 항목: ${kind}\n` +
          `대상 물질: ${label}\n` +
          (picked ? `판정 번호: ${picked.id}\nSMILES: ${picked.smiles}\n` : "") +
          `\n${memo || "(추가 전달 사항 없음)"}`,
      });
      setDone(true);
    } catch (e2) {
      setErr(e2 instanceof ApiError ? e2.message : "요청을 보내지 못했습니다.");
      setBusy(false);
    }
  }

  return (
    <>
      <PageTitle
        eyebrow="Follow-up"
        title="검토 요청"
        sub="Screening 결과를 근거로 담당 컨설턴트와 다음 절차를 협의합니다"
      />

      {err ? <div className="err">{err}</div> : null}

      <form onSubmit={submit} className="panel">
        <Section label="대상 물질" />
        {from && picked ? (
          <p className="t-body" style={{ marginBottom: "var(--gap)" }}>
            <b>{label}</b>
            {picked.withheld ? <span className="bdg b-hold" style={{ marginLeft: 8 }}>판정 보류</span>
              : picked.grade ? <span className="bdg b-na" style={{ marginLeft: 8 }}>{picked.grade}</span> : null}
            <Link href={"/result/" + picked.id} className="linkish" style={{ marginLeft: 12 }}>
              판정 결과 보기
            </Link>
          </p>
        ) : items.length ? (
          <div className="field">
            <label className="fl" htmlFor="mol">판정 기록에서 고르십시오</label>
            <select id="mol" className="fi" value={molId}
                    onChange={(e) => setMolId(e.target.value)}>
              {items.map((x) => (
                <option key={x.id} value={x.id}>
                  {(x.name ?? x.cas ?? x.inputValue)}
                  {x.withheld ? " · 판정 보류" : x.grade ? ` · ${x.grade}` : ""}
                </option>
              ))}
            </select>
          </div>
        ) : (
          <Note>
            아직 판정한 물질이 없습니다. <Link href="/assess" className="linkish">
            물질 등록</Link>에서 먼저 등록하십시오.
          </Note>
        )}

        <Section label="요청 내용" />
        <div className="field">
          <label className="fl" htmlFor="kind">요청 항목</label>
          <select id="kind" className="fi" value={kind}
                  onChange={(e) => setKind(e.target.value)}>
            {KINDS.map((k) => <option key={k} value={k}>{k}</option>)}
          </select>
        </div>
        <div className="field">
          <label className="fl" htmlFor="memo">담당자에게 전달할 내용</label>
          <textarea id="memo" className="fi" rows={6} value={memo}
                    placeholder="확인이 필요한 사항을 적어 주십시오."
                    onChange={(e) => setMemo(e.target.value)} />
        </div>

        <button className="btn btn-p" type="submit" disabled={busy || !items.length}>
          {busy ? <span className="spin" /> : "검토 요청 보내기"}
        </button>
        <Note>
          요청은 문의로 접수되어 담당자에게 전달됩니다. 답변은 마이페이지 ·
          문의 내역에서 확인하실 수 있습니다.
        </Note>
      </form>
    </>
  );
}
