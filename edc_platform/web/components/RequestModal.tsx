"use client";

/** 검토 요청 및 조치 · 판정 결과에서 바로 띄우는 폼
 *
 * 왜 모달인가
 *   요청은 **이 물질에 대한 행동**이다. 페이지를 옮기면 보고 있던 근거가
 *   사라지고, 돌아와도 어디까지 읽었는지 잃는다. 결과를 띄워 둔 채로
 *   적게 한다.
 *
 * `/request` 와의 관계
 *   메뉴로 들어오는 `/request` 는 물질을 고르는 드롭다운이 필요하다.
 *   여기는 물질이 이미 정해져 있으므로 고를 것이 없다. 보내는 곳은
 *   같은 문의 접수(`api.inquiry`)다 — 담당자에게 똑같이 쌓인다.
 */
import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { api, ApiError } from "@/lib/api";
import type { User } from "@/lib/types";

const KINDS = [
  "전문가 상세 검토",
  "추가 문헌·시험자료 검토",
  "기존 규제정보 확인",
  "고객 보고서 요청",
] as const;

export function RequestModal({
  open, onClose, user, analysisId, label, smiles, grade, withheld,
}: {
  open: boolean;
  onClose: () => void;
  user: User;
  analysisId: number;
  label: string;
  smiles: string;
  grade: string | null;
  withheld: boolean;
}) {
  const [kind, setKind] = useState<string>(KINDS[0]);
  const [memo, setMemo] = useState("");
  const [busy, setBusy] = useState(false);
  const [done, setDone] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const first = useRef<HTMLSelectElement | null>(null);

  // Esc 로 닫는다. 모달을 열어 두고 뒤의 화면을 읽을 일은 없으므로
  // 바깥 스크롤도 멈춘다.
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") onClose(); };
    document.addEventListener("keydown", onKey);
    const prev = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    first.current?.focus();
    return () => {
      document.removeEventListener("keydown", onKey);
      document.body.style.overflow = prev;
    };
  }, [open, onClose]);

  if (!open) return null;

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setErr(null);
    setBusy(true);
    try {
      await api.inquiry({
        kind: "보고서 문의",
        // 판정에 딸린 요청임을 알린다 — 서버가 보고서 요청 내역에도
        // 한 줄 남긴다. 본문 글만으로는 조회가 안 된다.
        analysisId,
        requestNote: kind,
        email: user.email,
        name: user.name,
        org: user.org ?? undefined,
        subject: `[검토 요청] ${kind} · ${label}`,
        body:
          `요청 항목: ${kind}\n` +
          `대상 물질: ${label}\n` +
          `판정 번호: ${analysisId}\n` +
          `SMILES: ${smiles}\n` +
          `판정: ${withheld ? "판정 보류" : grade ?? "—"}\n` +
          `\n${memo || "(추가 전달 사항 없음)"}`,
      });
      setDone(true);
    } catch (e2) {
      setErr(e2 instanceof ApiError ? e2.message : "요청을 보내지 못했습니다.");
      setBusy(false);
    }
  }

  return (
    <div className="modal-bd" onClick={onClose} role="presentation">
      <div className="modal modal-lg" onClick={(e) => e.stopPropagation()}
           role="dialog" aria-modal="true" aria-label="검토 요청 및 조치">
        {done ? (
          <>
            <h3 className="modal__t">요청이 접수되었습니다</h3>
            <p className="modal__p">
              담당 컨설턴트가 확인한 뒤 답변을 남기면 마이페이지 · 문의
              내역에서 보실 수 있습니다.
            </p>
            <div className="modal-btns">
              <Link href="/account/inquiries" className="btn">문의 내역 보기</Link>
              <button className="btn btn-p" type="button" onClick={onClose}>닫기</button>
            </div>
          </>
        ) : (
          <form onSubmit={submit}>
            <h3 className="modal__t">검토 요청 및 조치</h3>
            <p className="modal__p">
              <b>{label}</b> 에 대해 켐토피아에 다음 절차를 요청합니다.
            </p>

            {err ? <div className="err">{err}</div> : null}

            <div className="field">
              <label className="fl" htmlFor="rk">요청 항목</label>
              <select id="rk" ref={first} className="fi" value={kind}
                      onChange={(e) => setKind(e.target.value)}>
                {KINDS.map((k) => <option key={k} value={k}>{k}</option>)}
              </select>
            </div>
            <div className="field">
              <label className="fl" htmlFor="rm">담당자에게 전달할 내용</label>
              <textarea id="rm" className="fi" rows={5} value={memo} maxLength={4000}
                        placeholder="확인이 필요한 사항을 적어 주십시오. (선택)"
                        onChange={(e) => setMemo(e.target.value)} />
            </div>

            <div className="modal-btns">
              <button className="btn" type="button" onClick={onClose}>취소</button>
              <button className="btn btn-p" type="submit" disabled={busy}>
                {busy ? <span className="spin" /> : "요청 보내기"}
              </button>
            </div>
          </form>
        )}
      </div>
    </div>
  );
}
