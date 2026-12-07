"use client";

/** 문의 대화
 *
 * 문의가 서비스 DB에 쌓이는데 회신만 메일로 나가면 기록이 둘로 갈라진다.
 * 질문과 답변을 같은 자리에 둔다. 관리자 화면과 회원 화면이 같은 모양으로
 * 본다 — 담당자가 보낸 답변이 회원에게 그대로 보이는지 의심할 필요가 없다.
 */
import type { InquiryReply } from "@/lib/types";

export function InquiryThread({
  first, replies,
}: {
  /** 첫 글 · 문의 본문 */
  first: { author: string; createdAt: string; body: string };
  replies: InquiryReply[];
}) {
  return (
    <div className="thread">
      <Bubble
        author={first.author} at={first.createdAt} body={first.body} admin={false}
      />
      {replies.map((r) => (
        <Bubble key={r.id} author={r.author} at={r.createdAt} body={r.body}
                admin={r.isAdmin} />
      ))}
    </div>
  );
}

function Bubble({
  author, at, body, admin,
}: {
  author: string; at: string; body: string; admin: boolean;
}) {
  return (
    <div className={"msg" + (admin ? " a" : "")}>
      <div className="who">
        <b>{author}</b>
        {admin ? <i>담당자</i> : null}
        <span>{at.slice(0, 16).replace("T", " ")}</span>
      </div>
      <p>{body}</p>
    </div>
  );
}
