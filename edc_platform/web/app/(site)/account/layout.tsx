"use client";

/** 마이페이지 껍데기 · 왼쪽 메뉴 + 내용
 *
 * 기능을 한 화면에 늘어놓으면 크레딧 원장처럼 긴 표가 계정 정보를 밀어낸다.
 * 메뉴로 나누고 고른 것만 보여 준다. 주소가 나뉘므로 특정 화면을 바로
 * 열거나 뒤로 가기로 돌아올 수 있다.
 */
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useAuth } from "@/components/AuthProvider";
import { PageTitle } from "@/components/ui";

const ITEMS: Array<{
  href: string; label: string; hint: string; billableOnly?: boolean;
}> = [
  { href: "/account", label: "계정 정보", hint: "이메일 · 소속 · 가입일" },
  // 크레딧 기능 보류 · 되살릴 때 아래를 푼다.
  // { href: "/account/credits", label: "크레딧 내역", hint: "잔액 · 충전 · 원장",
  //   billableOnly: true },
  { href: "/account/usage", label: "사용량", hint: "등급별 판정 건수" },
  { href: "/account/inquiries", label: "문의 내역", hint: "보낸 문의 · 처리 상태" },
  { href: "/account/password", label: "비밀번호 변경", hint: "현재 비밀번호 확인" },
];

export default function AccountLayout({ children }: { children: React.ReactNode }) {
  const { user, loading } = useAuth();
  const path = usePathname();

  if (loading) return <div className="center"><span className="spin" /> 확인 중</div>;
  if (!user) {
    return (
      <>
        <PageTitle eyebrow="내 계정" title="마이페이지" sub="로그인이 필요합니다" />
        <Link href="/login" className="btn btn-p">로그인</Link>
      </>
    );
  }

  return (
    <>
      <PageTitle
        eyebrow="내 계정"
        title="마이페이지"
        sub={`${user.name}님`}
      />
      <div className="acct">
        <nav className="acct-menu">
          {ITEMS.filter((it) => !it.billableOnly || user.billable !== false)
            .map((it) => {
              // 계정 정보는 정확히 일치할 때만 활성. 나머지는 하위 경로까지 포함한다.
              const on = it.href === "/account"
                ? path === "/account"
                : path.startsWith(it.href);
              return (
                <Link key={it.href} href={it.href} className={on ? "on" : ""}>
                  <b>{it.label}</b>
                  <i>{it.hint}</i>
                </Link>
              );
            })}
        </nav>
        <div className="acct-body">{children}</div>
      </div>
    </>
  );
}
