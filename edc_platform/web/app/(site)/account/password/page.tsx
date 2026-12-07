"use client";

/** 마이페이지 · 비밀번호 변경
 *
 * 현재 비밀번호를 다시 확인한다. 세션 쿠키만으로 바꿀 수 있게 두면 자리를
 * 비운 사이 브라우저를 만진 사람이 계정을 가져갈 수 있다.
 */
import { useState } from "react";
import { api, ApiError } from "@/lib/api";
import { useAuth } from "@/components/AuthProvider";
import { Note, Section } from "@/components/ui";

export default function PasswordPage() {
  const { user } = useAuth();
  const [cur, setCur] = useState("");
  const [next, setNext] = useState("");
  const [next2, setNext2] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [ok, setOk] = useState(false);
  const [busy, setBusy] = useState(false);

  if (!user) return null;

  return (
    <>
      <Section label="비밀번호 변경" hint="현재 비밀번호를 다시 확인합니다" />
      {err ? <div className="err">{err}</div> : null}
      {ok ? (
        <div className="info">
          비밀번호를 변경했습니다. 다음 로그인부터 새 비밀번호를 쓰십시오.
        </div>
      ) : null}

      <form
        style={{ maxWidth: 620 }}
        onSubmit={(e) => {
          e.preventDefault();
          setErr(null);
          setOk(false);
          if (next !== next2) {
            setErr("새 비밀번호가 서로 다릅니다.");
            return;
          }
          setBusy(true);
          api.changePassword(cur, next)
            .then(() => {
              setOk(true);
              setCur(""); setNext(""); setNext2("");
            })
            .catch((x: unknown) =>
              setErr(x instanceof ApiError ? x.message : "변경하지 못했습니다."))
            .finally(() => setBusy(false));
        }}
      >
        <div className="field">
          <label className="fl" htmlFor="pc">현재 비밀번호</label>
          <input id="pc" className="fi" type="password" value={cur}
                 autoComplete="current-password"
                 onChange={(e) => setCur(e.target.value)} required />
        </div>
        <div className="row">
          <div className="col field">
            <label className="fl" htmlFor="pn">새 비밀번호</label>
            <input id="pn" className="fi" type="password" value={next}
                   autoComplete="new-password"
                   onChange={(e) => setNext(e.target.value)} required />
          </div>
          <div className="col field">
            <label className="fl" htmlFor="pn2">새 비밀번호 확인</label>
            <input id="pn2" className="fi" type="password" value={next2}
                   autoComplete="new-password"
                   onChange={(e) => setNext2(e.target.value)} required />
          </div>
        </div>
        <Note>10자 이상 · 대문자 · 소문자 · 숫자 · 기호 중 3종류 이상</Note>
        <button className="btn btn-p" type="submit" disabled={busy}>
          {busy ? <span className="spin" /> : "비밀번호 변경"}
        </button>
      </form>

      <Note>
        비밀번호를 잊은 경우의 재설정 메일은 구현하지 않았습니다. 로그인한
        상태에서만 바꿀 수 있습니다.
      </Note>
    </>
  );
}
