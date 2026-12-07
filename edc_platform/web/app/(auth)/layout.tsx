import Link from "next/link";

/** 로그인 화면의 껍데기
 *
 * 헤더 메뉴도 푸터도 없다. 로그인하지 않은 사람에게 메뉴를 보여 줘야
 * 눌러도 되돌아오기만 하므로, 이 화면에는 로그인과 회원가입만 둔다.
 */
export default function AuthLayout({ children }: { children: React.ReactNode }) {
  return (
    <div className="auth">
      <div className="auth-card">
        <Link href="/" className="auth-brand">
          <span className="mk" aria-hidden>🧪</span>
          <span className="wm">EDC Screening</span>
        </Link>
        {children}
      </div>
      <div className="auth-foot">
        <Link href="/">서비스 소개로 돌아가기</Link>
        <span>· 스크리닝 보조 도구이며 규제 판정을 대체하지 않습니다</span>
      </div>
    </div>
  );
}
