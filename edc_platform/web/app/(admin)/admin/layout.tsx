"use client";

/** 관리자 화면 가드와 상단 알림
 *
 * 화면 껍데기(전용 헤더)는 (admin)/layout.tsx가 맡는다.
 *
 * 이 가드는 권한 없는 사람이 빈 화면을 보지 않게 하는 안내일 뿐이다. 주소를
 * 직접 치면 그만이므로 실제 차단은 API가 /admin/* 전 경로에서 한다.
 */
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect } from "react";
import { useAuth } from "@/components/AuthProvider";


const MENU = [
  { href: "/admin", label: "운영 현황", hint: "회원 · 판정 · 문의 요약" },
  { href: "/admin/inquiries", label: "문의 관리", hint: "접수 · 답변" },
  { href: "/admin/users", label: "회원 관리", hint: "크레딧 · 권한 · 판정 내역" },
];

export default function AdminLayout({ children }: { children: React.ReactNode }) {
  const { user, loading } = useAuth();
  const path = usePathname();
  const router = useRouter();
  /** 들어올 자격이 없으면 관리자 로그인으로 보낸다.
   *
   * 안내 화면을 두지 않는 이유 · 이 주소는 서비스 어디에도 링크가 없다.
   * 주소를 직접 친 사람에게 필요한 것은 설명이 아니라 로그인 창이다.
   * 권한 없는 계정으로 들어온 경우의 안내는 그 화면이 맡는다.
   */
  useEffect(() => {
    if (loading) return;
    if (!user || user.role !== "admin") router.replace("/admin/login");
  }, [loading, user, router]);

  if (loading || !user || user.role !== "admin") {
    return <div className="center"><span className="spin" /> 확인 중</div>;
  }

  return (
    <div className="ashell">
      {/* 메뉴는 화면 왼쪽 끝에 붙이고 세로선으로 본문과 나눈다. */}
      <nav className="asb">
        {MENU.map((m) => {
          const on = m.href === "/admin"
            ? path === "/admin"
            : path.startsWith(m.href);
          return (
            <Link key={m.href} href={m.href} className={on ? "on" : ""}>
              <b>{m.label}</b>
              <i>{m.hint}</i>
            </Link>
          );
        })}
      </nav>
      <div className="abody">{children}</div>
    </div>
  );
}
