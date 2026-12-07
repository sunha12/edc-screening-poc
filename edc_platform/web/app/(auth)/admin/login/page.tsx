"use client";

/** 관리자 로그인
 *
 * /admin 은 로그인하지 않은 사람을 이 화면으로 보낸다. 일반 로그인 화면으로
 * 보내면 로그인 후 어디로 가야 하는지가 흐려지고, 관리자 콘솔의 입구라는
 * 사실도 드러나지 않는다.
 *
 * (auth) 그룹이라 헤더·푸터가 없다. 주소는 /admin/login 그대로다.
 */
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { api, ApiError } from "@/lib/api";
import { useAuth } from "@/components/AuthProvider";

const WARM_PATH = "/admin";

export default function AdminLoginPage() {
  const router = useRouter();
  const { user, setUser } = useAuth();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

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

  // 이미 관리자로 로그인했으면 폼을 볼 이유가 없다
  useEffect(() => {
    if (user?.role === "admin") router.replace("/admin");
  }, [user, router]);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setErr(null);
    setBusy(true);
    try {
      // 관리자가 아니면 API가 403을 주고 세션을 만들지 않는다.
      // 일반 로그인으로 들여보낸 뒤 화면에서 되돌리면 그 사이 세션이 열린다.
      const { user: u } = await api.adminLogin(email, password);
      setUser(u);
      router.replace("/admin");
    } catch (x) {
      setErr(x instanceof ApiError ? x.message : "로그인할 수 없습니다.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <div className="auth-head">
        <b>관리자 로그인</b>
        <span>운영 현황 · 문의 · 회원 관리</span>
      </div>

      {err ? <div className="err">{err}</div> : null}

      {user && user.role !== "admin" ? (
        <div className="info">
          현재 <b>{user.email}</b> 계정으로 로그인되어 있습니다. 이 계정에는
          관리자 권한이 없습니다.
        </div>
      ) : null}

      <form onSubmit={submit}>
        <div className="field">
          <label className="fl" htmlFor="ae">관리자 이메일</label>
          <input id="ae" className="fi" type="email" value={email}
                 autoComplete="username" placeholder="admin@company.com"
                 onChange={(e) => setEmail(e.target.value)} required />
        </div>
        <div className="field">
          <label className="fl" htmlFor="ap">비밀번호</label>
          <input id="ap" className="fi" type="password" value={password}
                 autoComplete="current-password"
                 onChange={(e) => setPassword(e.target.value)} required />
        </div>
        <button className="btn btn-p btn-full" type="submit" disabled={busy}>
          {busy ? <span className="spin" /> : "관리자로 로그인"}
        </button>
      </form>

      <p className="auth-note">
        관리자 권한은 기존 관리자가 회원 관리 화면에서 지정합니다. 일반 이용은{" "}
        <Link href="/login">일반 로그인</Link>을 쓰십시오.
      </p>
    </>
  );
}
