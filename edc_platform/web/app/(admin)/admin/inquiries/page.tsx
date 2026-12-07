"use client";

/** 관리자 · 문의 관리
 *
 * 미처리가 위로 온다. 처리 표시는 담당자가 회신을 보낸 뒤 직접 누른다 —
 * 메일 발송이 연동되지 않아 시스템이 자동으로 알 방법이 없다.
 */
import { useCallback, useEffect, useState } from "react";
import { api, ApiError } from "@/lib/api";
import type { AdminInquiry } from "@/lib/types";
import { useAuth } from "@/components/AuthProvider";
import { NOTICE_EVENT } from "@/components/AdminNotices";
import { InquiryThread } from "@/components/InquiryThread";
import { Note, Section } from "@/components/ui";

const PER_PAGE = 10;

export default function AdminInquiriesPage() {
  const { user } = useAuth();
  const [items, setItems] = useState<AdminInquiry[] | null>(null);
  const [filter, setFilter] = useState<"0" | "1" | "all">("all");
  const [open, setOpen] = useState<number | null>(null);
  const [page, setPage] = useState(1);
  const [err, setErr] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const [sending, setSending] = useState(false);

  const load = useCallback(async (f: "0" | "1" | "all") => {
    try {
      const r = await api.adminInquiries(f);
      setItems(r.items);
      setPage(1);
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : "문의를 불러올 수 없습니다.");
      setItems([]);
    }
  }, []);

  useEffect(() => {
    if (user?.role !== "admin") return;
    void load(filter);
  }, [user, filter, load]);

  if (user?.role !== "admin") return null;

  const total = items?.length ?? 0;
  const pages = Math.max(1, Math.ceil(total / PER_PAGE));
  const cur = Math.min(page, pages);
  const shown = items?.slice((cur - 1) * PER_PAGE, cur * PER_PAGE) ?? [];

  /** 답변 칸 열기 · 처리 완료는 손으로 누르는 것이 아니라 답변의 결과다.
   *
   * 답변도 없이 처리 완료부터 누를 수 있으면 상태가 사실과 어긋난다.
   */
  function openReply(id: number) {
    setOpen(id);
    setDraft("");
    // 펼쳐진 뒤에 입력칸으로 커서를 옮긴다
    requestAnimationFrame(() => {
      const el = document.getElementById("rp" + id) as HTMLTextAreaElement | null;
      el?.focus();
      el?.scrollIntoView({ block: "center", behavior: "smooth" });
    });
  }

  return (
    <>
      {err ? <div className="err">{err}</div> : null}

      <Section label="문의 관리" hint={items ? `${total}건` : undefined} />

      <div className="row" style={{ alignItems: "flex-end" }}>
        <div style={{ flex: "0 0 180px" }}>
          <label className="fl">상태</label>
          <select className="fi" value={filter}
                  onChange={(e) => setFilter(e.target.value as "0" | "1" | "all")}>
            <option value="all">전체</option>
            <option value="0">미처리</option>
            <option value="1">처리 완료</option>
          </select>
        </div>
      </div>

      {!items ? (
        <div className="center"><span className="spin" /> 불러오는 중</div>
      ) : total === 0 ? (
        <div className="info">해당하는 문의가 없습니다.</div>
      ) : (
        <>
          <table className="rt" style={{ marginTop: 12 }}>
            <thead>
              <tr>
                <th style={{ width: "14%" }}>접수 일시</th>
                <th style={{ width: "12%" }}>분류</th>
                <th style={{ width: "18%" }}>보낸 사람</th>
                <th>제목</th>
                <th style={{ width: "13%" }}>상태</th>
              </tr>
            </thead>
            <tbody>
              {shown.map((q) => (
                <tr key={q.id} className={!q.handled ? "hot" : ""}>
                  <td>{q.createdAt.slice(0, 16).replace("T", " ")}</td>
                  <td>{q.kind}</td>
                  <td>
                    {q.name}
                    <br />
                    <span className="mono" style={{ fontSize: "var(--fs-sm)" }}>{q.email}</span>
                    {q.member ? null : (
                      <span className="clip">비회원</span>
                    )}
                  </td>
                  <td>
                    <button
                      className="linkish"
                      onClick={() => {
                        setOpen(open === q.id ? null : q.id);
                        setDraft("");
                      }}
                    >
                      {q.subject}
                    </button>
                    {q.files.length > 0 ? (
                      <span className="clip"> 🖼 {q.files.length}</span>
                    ) : null}
                    {q.replies.length > 0 ? (
                      <span className="clip"> 답변 {q.replies.length}</span>
                    ) : null}
                    {open === q.id ? (
                      <>
                        <InquiryThread
                          first={{ author: q.name, createdAt: q.createdAt, body: q.body }}
                          replies={q.replies}
                        />
                        {q.org ? <Note>소속 · {q.org}</Note> : null}
                        {q.files.length > 0 ? (
                          <div className="thumbs">
                            {q.files.map((f) => (
                              <figure key={f.id}>
                                <a href={`/api/admin/inquiries/${q.id}/files/${f.id}`}
                                   target="_blank" rel="noreferrer">
                                  {/* 서버가 내려주는 첨부 원본이다 */}
                                  {/* eslint-disable-next-line @next/next/no-img-element */}
                                  <img src={`/api/admin/inquiries/${q.id}/files/${f.id}`}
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
                            setSending(true);
                            api.adminReply(q.id, draft)
                              .then(async () => {
                                setDraft("");
                                await load(filter);
                                window.dispatchEvent(new Event(NOTICE_EVENT));
                              })
                              .catch((x: unknown) =>
                                setErr(x instanceof ApiError
                                  ? x.message : "답변을 보내지 못했습니다."))
                              .finally(() => setSending(false));
                          }}
                        >
                          <label className="fl" htmlFor={"rp" + q.id}>답변</label>
                          <textarea
                            id={"rp" + q.id} className="fi" rows={4} value={draft}
                            maxLength={4000}
                            placeholder="회원이 마이페이지 · 문의 내역에서 이 답변을 봅니다."
                            onChange={(e) => setDraft(e.target.value)}
                            required
                          />
                          <div className="row" style={{ marginTop: 8, alignItems: "center" }}>
                            <button className="btn btn-p btn-sm" type="submit"
                                    disabled={sending}>
                              {sending ? <span className="spin" /> : "답변 보내기"}
                            </button>
                            <Note>
                              답변을 보내면 처리 완료로 표시됩니다.
                              {q.member
                                ? ""
                                : " 이 문의는 계정 없이 접수되어 회원이 답변을 볼 수 없습니다. 아래 주소로 메일 회신하십시오."}
                            </Note>
                          </div>
                          {q.member ? null : (
                            <Note>
                              회신 주소 · <span className="mono">{q.email}</span>
                            </Note>
                          )}
                        </form>
                      </>
                    ) : null}
                  </td>
                  <td>
                    <div className="st">
                      {q.handled
                        ? <span className="pass">처리 완료</span>
                        : <span style={{ color: "var(--med)", fontWeight: 700 }}>접수</span>}
                      <button
                        className={"btn btn-sm" + (q.handled ? "" : " btn-p")}
                        onClick={() => openReply(q.id)}
                      >
                        {q.handled ? "답변 추가" : "답변하기"}
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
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
            제목을 누르면 대화와 첨부가 펼쳐집니다. 답변은 이 화면에서 보내고
            회원은 마이페이지 · 문의 내역에서 봅니다. 답변을 보내면 처리 완료로
            바뀌고, 회원이 다시 쓰면 미처리로 돌아옵니다.
          </Note>
        </>
      )}
    </>
  );
}
