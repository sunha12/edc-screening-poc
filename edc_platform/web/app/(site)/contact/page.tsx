"use client";

/** 문의하기
 *
 * 로그인하지 않아도 보낼 수 있다. 도입을 검토하는 쪽이 계정을 만들기 전에
 * 먼저 묻기 때문이다. 로그인 상태면 이름·이메일·소속을 채워 둔다.
 *
 * 메일 발송은 연동하지 않았다. 문의는 DB(inquiries)에 쌓인다.
 */
import Link from "next/link";
import { useEffect, useState } from "react";
import { api, ApiError } from "@/lib/api";
import { useAuth } from "@/components/AuthProvider";
import ImageAttach, { imagePayload, type PickedImage } from "@/components/ImageAttach";
import { Note, PageTitle, Section } from "@/components/ui";

const KINDS = ["도입 문의", "기술 문의", "보고서 문의", "오류 신고", "기타"];

export default function ContactPage() {
  const { user } = useAuth();
  const [kind, setKind] = useState(KINDS[0]);
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [org, setOrg] = useState("");
  const [subject, setSubject] = useState("");
  const [body, setBody] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [done, setDone] = useState(false);
  const [files, setFiles] = useState<PickedImage[]>([]);

  useEffect(() => {
    if (!user) return;
    setName((v) => v || user.name);
    setEmail((v) => v || user.email);
    setOrg((v) => v || (user.org ?? ""));
  }, [user]);

  if (done) {
    return (
      <>
        <PageTitle eyebrow="문의" title="문의하기" sub="접수되었습니다" />
        <div className="info">
          문의가 접수되었습니다. 적어 주신 이메일(<b>{email}</b>)로 회신합니다.
          영업일 기준 2일 이내에 답변드립니다.
        </div>
        <div className="row">
          <button className="btn" onClick={() => {
            setDone(false); setSubject(""); setBody(""); setFiles([]);
          }}>
            문의 하나 더 보내기
          </button>
          <Link href="/" className="btn">서비스 소개로</Link>
        </div>
      </>
    );
  }

  return (
    <>
      <PageTitle
        title="문의하기"
        sub="도입·기술·보고서 관련 문의를 남기십시오. 로그인 없이 보낼 수 있습니다"
      />

      {err ? <div className="err">{err}</div> : null}

      <div style={{ maxWidth: 720 }}>
        <Section label="문의 내용" />
        <form
          onSubmit={(e) => {
            e.preventDefault();
            setErr(null);
            setBusy(true);
            api.inquiry({
              kind, email, name, org: org || undefined, subject, body,
              files: imagePayload(files),
            })
              .then(() => setDone(true))
              .catch((x: unknown) =>
                setErr(x instanceof ApiError ? x.message : "문의를 보내지 못했습니다."))
              .finally(() => setBusy(false));
          }}
        >
          <div className="row">
            <div style={{ flex: "0 0 180px" }} className="field">
              <label className="fl" htmlFor="kind">분류</label>
              <select id="kind" className="fi" value={kind}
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

          <div className="row">
            <div className="col field">
              <label className="fl" htmlFor="nm">이름</label>
              <input id="nm" className="fi" value={name} maxLength={60}
                     onChange={(e) => setName(e.target.value)} required />
            </div>
            <div className="col field">
              <label className="fl" htmlFor="em">회신 이메일</label>
              <input id="em" className="fi" type="email" value={email}
                     placeholder="name@company.com"
                     onChange={(e) => setEmail(e.target.value)} required />
            </div>
            <div className="col field">
              <label className="fl" htmlFor="og">소속 · 선택</label>
              <input id="og" className="fi" value={org} maxLength={120}
                     onChange={(e) => setOrg(e.target.value)} />
            </div>
          </div>

          <div className="field">
            <label className="fl" htmlFor="bd">내용</label>
            <textarea id="bd" className="fi" rows={8} value={body} maxLength={4000}
                      placeholder="판정 대상 물질의 종류, 예상 건수, 필요한 산출물 양식을 적어 주시면 더 빠르게 답변드릴 수 있습니다."
                      onChange={(e) => setBody(e.target.value)} required />
            <Note>{body.length} / 4,000자</Note>
          </div>

          <ImageAttach files={files} onChange={setFiles} />

          <button className="btn btn-p" type="submit" disabled={busy}>
            {busy ? <span className="spin" /> : "문의 보내기"}
          </button>
        </form>

        <div className="warn" style={{ marginTop: 16 }}>
          <b>메일 발송은 연동되지 않았습니다.</b> 문의는 서비스 DB에 기록되고
          담당자가 확인합니다. 실서비스 전환 시 메일 알림을 붙입니다. 급한 건은
          켐토피아 담당자에게 직접 연락하십시오.
        </div>

        <Section label="판정 결과에 대한 문의라면" />
        <Note>
          해당 물질의 판정 번호(분석 내역의 <b>#번호</b>)를 함께 적어 주십시오.
          적용범위 판정과 유사물질 근거를 같이 확인합니다. 등급이 낮게 나온 이유를
          묻는 문의가 가장 많은데, 대부분 적용범위 밖이라 판정을 보류한 경우입니다.
        </Note>
      </div>
    </>
  );
}
