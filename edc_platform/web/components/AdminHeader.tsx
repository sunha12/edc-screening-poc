"use client";

/** 관리자 헤더 · 서비스 헤더와 별개다
 *
 * 같은 헤더를 쓰면 지금 보고 있는 것이 고객 화면인지 운영 화면인지 흐려진다.
 * 색을 뒤집어(짙은 바탕) 한눈에 구분되게 한다. 메뉴는 사이드바가 맡고
 * 여기에는 알림·계정·서비스 화면으로 돌아가는 길만 둔다.
 */
import Link from "next/link";
import { useRouter } from "next/navigation";
import AdminNotices from "./AdminNotices";
import { useAuth } from "./AuthProvider";

export default function AdminHeader() {
  const router = useRouter();
  const { user, logout } = useAuth();

  return (
    <header className="ahdr">
      <div className="ahdr-in">
        <Link href="/admin" className="abrand">
          <span className="mk" aria-hidden>🧪</span>
          <span className="wm">EDC Screening</span>
          <span className="tag">관리자</span>
        </Link>

        <div className="ahdr-right">
          <AdminNotices />
          {user ? <span className="awho">{user.name}</span> : null}
          <Link href="/" className="abtn">서비스 화면</Link>
          <button
            className="abtn"
            onClick={async () => { await logout(); router.replace("/admin/login"); }}
          >
            로그아웃
          </button>
        </div>
      </div>
    </header>
  );
}
