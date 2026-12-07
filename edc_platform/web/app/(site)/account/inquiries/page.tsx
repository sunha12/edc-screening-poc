"use client";

/** 마이페이지 · 문의 내역
 *
 * 로그인한 계정으로 보낸 문의만 보인다. 제목을 누르면 보낸 내용이 펼쳐진다.
 * 새 문의도 이 화면에서 바로 쓴다 — 내역을 보다가 하나 더 묻는 흐름이라
 * 다른 화면으로 보낼 이유가 없다.
 */
import { useCallback, useEffect, useState } from "react";
import { api, ApiError } from "@/lib/api";
import type { Inquiry } from "@/lib/types";
import { useAuth } from "@/components/AuthProvider";
import { InquiryThread } from "@/components/InquiryThread";
import ImageAttach, { imagePayload, type PickedImage } from "@/components/ImageAttach";
import { Note, Section } from "@/components/ui";

const KINDS = ["도입 문의", "기술 문의", "보고서 문의", "오류 신고", "기타"];
const PER_PAGE = 10;

export default function InquiriesPage() {
  const { user } = useAuth();
  const [items, setItems] = useState<Inquiry[] | null>(null);
  const [open, setOpen] = useState<number | null>(null);
  const [page, setPage] = useState(1);
  const [err, setErr] = useState<string | null>(null);

  // 새 문의 작성
  const [form, setForm] = useState(false);
  const [kind, setKind] = useState(KINDS[0]);
  const [subject, setSubject] = useState("");
  const [body, setBody] = useState("");
  const [sendErr, setSendErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [sent, setSent] = useState(false);
  const [files, setFiles] = useState<PickedImage[]>([]);
  const [draft, setDraft] = useState("");
  const [replying, setReplying] = useState(false);

  const load = useCallback(async () => {
    try {
      const r = await api.myInquiries();
      setItems(r.items);
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : "문의 내역을 불러올 수 없습니다.");
      setItems([]);
    }
  }, []);

  useEffect(() => { if (user) void load(); }, [user, load]);

  if (!user) return null;

  const total = items?.length ?? 0;
  const pages = Math.max(1, Math.ceil(total / PER_PAGE));
  const cur = Math.min(page, pages);
  const shown = items?.slice((cur - 1) * PER_PAGE, cur * PER_PAGE) ?? [];

  function send(e: React.FormEvent) {
    e.preventDefault();
    if (!user) return;
    setSendErr(null);
    setBusy(true);
    api.inquiry({
      kind, subject, body,
      email: user.email, name: user.name, org: user.org ?? undefined,
      files: imagePayload(files),
    })
      .then(async () => {
        setSubject(""); setBody(""); setFiles([]); setForm(false); setSent(true);
        setPage(1);
        await load();
      })
      .catch((x: unknown) =>
        setSendErr(x instanceof ApiError ? x.message : "문의를 보내지 못했습니다."))
      .finally(() => setBusy(false));
  }

  return (
    <>
      {err ? <div className="err">{err}</div> : null}

      <Section label="문의 내역" hint={items ? `${total}건` : undefined} />

      <div className="tbar">
        <button
          className={form ? "btn" : "btn btn-p"}
          onClick={() => { setForm(!form); setSent(false); setSendErr(null); }}
        >
          {form ? "작성 취소" : "문의하기"}
        </button>
      </div>

      {sent ? (
        <div className="info">
          문의가 접수되었습니다. 회신은 <b>{user.email}</b>로 갑니다.
          영업일 기준 2일 이내에 답변드립니다.
        </div>
      ) : null}

      {form ? (
        <form className="panel" onSubmit={send}>
          {sendErr ? <div className="err">{sendErr}</div> : null}
          <div className="row">
            <div style={{ flex: "0 0 180px" }} className="field">
              <label className="fl" htmlFor="kd">분류</label>
              <select id="kd" className="fi" value={kind}
                      onChange={(e) => setKind(e.target.value)}>
                {KINDS.map((k) => <option key={k} value={k}>{k}</option>)}
              </select>
            </div>
            <div className="col field">
              <label className="fl" htmlFor="sj">제목</label>
              <input id="sj" className="fi" value={subject} maxLength={200}
                     placeholder="물질 50건 일괄 판정이 가능한지 문의드립니다"
                     onChange={(e) => setSubject(e.target.value)} required />
            </div>
          </div>
          <div className="field">
            <label className="fl" htmlFor="bd">내용</label>
            <textarea id="bd" className="fi" rows={6} value={body} maxLength={4000}
                      placeholder="판정 결과에 대한 문의라면 분석 내역의 #번호를 함께 적어 주십시오."
                      onChange={(e) => setBody(e.target.value)} required />
            <Note>
              {body.length} / 4,000자 · 답변은 이 화면의 문의 내역에 달립니다
            </Note>
          </div>
          <ImageAttach files={files} onChange={setFiles} />

          <button className="btn btn-p" type="submit" disabled={busy}>
            {busy ? <span className="spin" /> : "문의 보내기"}
          </button>
        </form>
      ) : null}

      {!items ? (
        <div className="center"><span className="spin" /> 불러오는 중</div>
      ) : total === 0 ? (
        <div className="info">
          보낸 문의가 없습니다. 위의 문의하기 버튼을 눌러 작성하십시오.
        </div>
      ) : (
        <>
          <table className="rt">
            <thead>
              <tr>
                <th style={{ width: "17%" }}>보낸 일시</th>
                <th style={{ width: "15%" }}>분류</th>
                <th>제목</th>
                <th style={{ width: "14%" }}>상태</th>
              </tr>
            </thead>
            <tbody>
              {shown.map((q) => (
                <tr key={q.id}>
                  <td>{q.createdAt.slice(0, 16).replace("T", " ")}</td>
                  <td>{q.kind}</td>
                  <td>
                    <button
                      className="linkish"
                      onClick={() => {
                        setOpen(open === q.id ? null : q.id);
                        setDraft("");
                      }}
                    >
                      {q.subject}
                      {q.files.length > 0 ? (
                        <span className="clip"> 🖼 {q.files.length}</span>
                      ) : null}
                      {q.replies.length > 0 ? (
                        <span className="clip"> 답변 {q.replies.length}</span>
                      ) : null}
                    </button>
                    {open === q.id ? (
                      <>
                        <InquiryThread
                          first={{ author: user.name, createdAt: q.createdAt, body: q.body }}
                          replies={q.replies}
                        />
                        {q.files.length > 0 ? (
                          <div className="thumbs">
                            {q.files.map((f) => (
                              <figure key={f.id}>
                                <a href={`/api/inquiries/${q.id}/files/${f.id}`}
                                   target="_blank" rel="noreferrer">
                                  {/* 서버가 내려주는 첨부 원본이다 */}
                                  {/* eslint-disable-next-line @next/next/no-img-element */}
                                  <img src={`/api/inquiries/${q.id}/files/${f.id}`}
                                       alt={f.name} />
                                </a>
                                <figcaption>
                                  <span title={f.name}>{f.name}</span>
                                  <b>{Math.round(f.bytes / 1024)}KB</b>
                                </figcaption>
                              </figure>
                            ))}
                          </div>
                        ) : null}

                        <form
                          className="reply"
                          onSubmit={(e) => {
                            e.preventDefault();
                            setErr(null);
                            setReplying(true);
                            api.replyInquiry(q.id, draft)
                              .then(async () => { setDraft(""); await load(); })
                              .catch((x: unknown) =>
                                setErr(x instanceof ApiError
                                  ? x.message : "보내지 못했습니다."))
                              .finally(() => setReplying(false));
                          }}
                        >
                          <label className="fl" htmlFor={"rq" + q.id}>이어서 쓰기</label>
                          <textarea id={"rq" + q.id} className="fi" rows={3}
                                    value={draft} maxLength={4000}
                                    placeholder="답변에 대해 더 물을 내용을 적으십시오."
                                    onChange={(e) => setDraft(e.target.value)} required />
                          <button className="btn btn-sm btn-p" type="submit"
                                  style={{ marginTop: 8 }} disabled={replying}>
                            {replying ? <span className="spin" /> : "보내기"}
                          </button>
                        </form>
                      </>
                    ) : null}
                  </td>
                  <td>
                    {q.handled
                      ? <span className="pass">처리 완료</span>
                      : <span style={{ color: "var(--muted)" }}>접수</span>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>

          {pages > 1 ? (
            <div className="pager">
              <button className="btn btn-sm" disabled={cur === 1}
                      onClick={() => { setPage(cur - 1); setOpen(null); }}>
                이전
              </button>
              {Array.from({ length: pages }, (_, i) => i + 1).map((n) => (
                <button
                  key={n}
                  className={"btn btn-sm" + (n === cur ? " on" : "")}
                  onClick={() => { setPage(n); setOpen(null); }}
                >
                  {n}
                </button>
              ))}
              <button className="btn btn-sm" disabled={cur === pages}
                      onClick={() => { setPage(cur + 1); setOpen(null); }}>
                다음
              </button>
            </div>
          ) : null}

          <Note>
            제목을 누르면 대화가 펼쳐집니다. 담당자 답변도 이 자리에 달리고,
            이어서 다시 물을 수 있습니다. 답변이 달리면 상태가 처리 완료로
            바뀝니다.
          </Note>
        </>
      )}

      <Note>
        로그인하지 않고 보낸 문의는 계정에 연결되지 않아 여기 표시되지 않습니다.
      </Note>
    </>
  );
}
