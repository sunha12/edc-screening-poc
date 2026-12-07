"use client";

/** 로그인 · 회원가입
 *
 * (auth) 그룹이라 헤더·푸터가 없는 화면 전체를 쓴다. 이 화면에는 로그인과
 * 회원가입만 둔다.
 *
 * 세션은 API가 httpOnly 쿠키로 내린다. 웹은 토큰을 보관하지 않는다.
 */
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { api, ApiError } from "@/lib/api";
import { useAuth } from "@/components/AuthProvider";
import { HOME_BY_TIER } from "@/components/Header";

const WARM_PATH = "/assess";

export default function LoginPage() {
  const router = useRouter();
  const { user, setUser } = useAuth();
  const [tab, setTab] = useState<"in" | "up">("in");
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [sEmail, setSEmail] = useState("");
  const [sName, setSName] = useState("");
  const [sOrg, setSOrg] = useState("");
  const [sPw, setSPw] = useState("");
  const [sPw2, setSPw2] = useState("");
  const [agree, setAgree] = useState(false);

  /** 개발 서버 예열
   *
   * 로그인은 90ms면 끝난다. 기다리게 만드는 것은 로그인 뒤에 열리는 화면을
   * next dev가 그때 처음 컴파일하기 때문이다(물질 등록은 Ketcher까지 묶여
   * 있어 첫 진입이 10초를 넘는다). 비밀번호를 입력하는 동안 미리 받아 둔다.
   * 운영 빌드에는 컴파일 단계가 없으므로 개발에서만 한다.
   */
  useEffect(() => {
    if (process.env.NODE_ENV !== "development") return;
    void fetch(WARM_PATH).catch(() => {});
  }, []);

  /** 로그인 뒤에 갈 곳.
   *
   * 아래 effect 가 user 가 생기는 순간 되돌려 보내는데, 그 기본값이 /assess
   * 다. 어디로 갈지를 한 곳에 두고 effect 가 그것을 읽게 한다.
   */
  const dest = useRef("/assess");

  // 이미 로그인한 사람에게 로그인 폼을 보여 줄 이유가 없다
  useEffect(() => { if (user) router.replace(dest.current); }, [user, router]);

  async function run(
    fn: () => Promise<{ user: typeof user }>,
    to: string = "/assess",
  ) {
    setErr(null);
    setBusy(true);
    dest.current = to;
    try {
      // fn 안에서 dest 를 바꿀 수 있다 (tier 를 받은 뒤 갈 곳을 정하는 경우)
      const { user: u } = await fn();
      setUser(u);
      router.push(dest.current);
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : "요청을 처리할 수 없습니다.");
      setBusy(false);
    }
  }

  if (user) {
    return <div className="center"><span className="spin" /> 이동 중</div>;
  }

  return (
    <>
      <div className="tabs">
        <button className={tab === "in" ? "on" : ""} onClick={() => setTab("in")}>
          로그인
        </button>
        <button className={tab === "up" ? "on" : ""} onClick={() => setTab("up")}>
          회원가입
        </button>
      </div>

      {err ? <div className="err">{err}</div> : null}

      {tab === "in" ? (
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void run(async () => {
              const r = await api.login(email, password);
              dest.current = HOME_BY_TIER[r.user?.tier ?? "customer"];
              return r;
            }, "/assess");
          }}
        >
          <div className="field">
            <label className="fl" htmlFor="em">이메일</label>
            <input id="em" className="fi" type="email" value={email}
                   placeholder="name@company.com" autoComplete="username"
                   onChange={(e) => setEmail(e.target.value)} required />
          </div>
          <div className="field">
            <label className="fl" htmlFor="pw">비밀번호</label>
            <input id="pw" className="fi" type="password" value={password}
                   autoComplete="current-password"
                   onChange={(e) => setPassword(e.target.value)} required />
          </div>
          <button className="btn btn-p btn-full" type="submit" disabled={busy}>
            {busy ? <span className="spin" /> : "로그인"}
          </button>

        </form>
      ) : (
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (sPw !== sPw2) { setErr("비밀번호가 일치하지 않습니다."); return; }
            void run(() => api.signup({
              email: sEmail, name: sName, password: sPw,
              org: sOrg || undefined, agree,
            }));
          }}
        >
          <div className="row">
            <div className="col field">
              <label className="fl" htmlFor="se">이메일</label>
              <input id="se" className="fi" type="email" value={sEmail}
                     placeholder="name@company.com"
                     onChange={(e) => setSEmail(e.target.value)} required />
            </div>
            <div className="col field">
              <label className="fl" htmlFor="sn">이름</label>
              <input id="sn" className="fi" value={sName}
                     onChange={(e) => setSName(e.target.value)} required />
            </div>
          </div>
          <div className="field">
            <label className="fl" htmlFor="so">소속 · 회사명 (선택)</label>
            <input id="so" className="fi" value={sOrg}
                   onChange={(e) => setSOrg(e.target.value)} />
          </div>
          <div className="row">
            <div className="col field">
              <label className="fl" htmlFor="sp">비밀번호</label>
              <input id="sp" className="fi" type="password" value={sPw}
                     autoComplete="new-password"
                     onChange={(e) => setSPw(e.target.value)} required />
            </div>
            <div className="col field">
              <label className="fl" htmlFor="sp2">비밀번호 확인</label>
              <input id="sp2" className="fi" type="password" value={sPw2}
                     autoComplete="new-password"
                     onChange={(e) => setSPw2(e.target.value)} required />
            </div>
          </div>
          <p className="auth-note" style={{ marginTop: -4 }}>
            10자 이상 · 대문자 · 소문자 · 숫자 · 기호 중 3종류 이상
          </p>
          <div className="field">
            <label style={{ fontSize: "var(--fs-sm)", display: "flex", gap: 7, alignItems: "flex-start" }}>
              <input type="checkbox" checked={agree}
                     onChange={(e) => setAgree(e.target.checked)} />
              <span>
                본 도구가 스크리닝 보조 도구이며 규제 판정을 대체하지 않는다는
                점에 동의합니다.
              </span>
            </label>
          </div>
          <button className="btn btn-p btn-full" type="submit" disabled={busy}>
            {busy ? <span className="spin" /> : "가입하기"}
          </button>

          <div className="warn" style={{ marginTop: 14 }}>
            <b>보안 고지</b> · 본 서비스는 연구 과제 PoC입니다. 비밀번호는
            scrypt로 해시해 저장하고 세션은 httpOnly 쿠키로 관리하지만,
            이메일 인증·로그인 시도 제한·HTTPS 강제는 구현하지 않았습니다.{" "}
            <b>다른 서비스에서 쓰는 비밀번호를 재사용하지 마십시오.</b>
          </div>
        </form>
      )}
    </>
  );
}
