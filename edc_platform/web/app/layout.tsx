import type { Metadata } from "next";
import "@/styles/globals.css";
import { AuthProvider } from "@/components/AuthProvider";
import { ToastProvider } from "@/components/Toast";

export const metadata: Metadata = {
  title: "EDC Screening · AI 기반 내분비계 교란물질 스크리닝",
  description:
    "화학물질의 내분비계 교란(EDC) 가능성을 스크리닝해 검토 우선순위를 제시하고, "
    + "판단 근거·적용범위·불확실성을 규제 문서 양식으로 산출합니다.",
};

/** 루트는 껍데기만 둔다.
 *
 *  서비스 화면은 (site) — 헤더 · 컨테이너 · 푸터
 *  로그인·회원가입은 (auth) — 화면 전체를 쓰는 별도 껍데기
 *
 *  괄호 폴더는 주소에 나타나지 않는다. /login 은 그대로 /login 이다.
 */
export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="ko">
      <body>
        <AuthProvider>
          <ToastProvider>{children}</ToastProvider>
        </AuthProvider>
      </body>
    </html>
  );
}
