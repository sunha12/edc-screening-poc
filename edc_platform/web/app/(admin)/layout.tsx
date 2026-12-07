import AdminHeader from "@/components/AdminHeader";

/** 관리자 영역의 껍데기 · 서비스 헤더·푸터를 쓰지 않는다.
 *
 * 가운데 정렬 컨테이너를 두지 않는다. 사이드바가 화면 왼쪽 끝에 붙고
 * 세로선으로 본문과 나뉘는 구조라, 폭을 가둬 두면 선이 허공에 뜬다.
 */
export default function AdminGroupLayout({
  children,
}: { children: React.ReactNode }) {
  return (
    <>
      <AdminHeader />
      <main>{children}</main>
    </>
  );
}
