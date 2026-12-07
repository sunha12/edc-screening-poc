import Header from "@/components/Header";
import { LoginGateProvider } from "@/components/LoginGate";
import { Footer } from "@/components/ui";

/** 서비스 화면의 껍데기 · 헤더와 푸터가 붙는다. */
export default function SiteLayout({ children }: { children: React.ReactNode }) {
  return (
    <LoginGateProvider>
      <Header />
      <main>
        <div className="container">{children}</div>
      </main>
      <Footer />
    </LoginGateProvider>
  );
}
