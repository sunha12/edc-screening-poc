"use client";

/** 고정 헤더 바 · 로고(좌) + 텍스트 메뉴 + 계정(우)
 *
 * Next.js Link는 클라이언트 내비게이션이므로 페이지 이동에 상태가 유지된다.
 * Streamlit 판에서 st.page_link를 써야 했던 제약이 여기서는 없다.
 */
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import type { Tier } from "@/lib/types";
import { useAuth } from "./AuthProvider";
import { useLoginGate } from "./LoginGate";

/** 메뉴는 **tier 로 갈린다.**
 *
 * 세 층이 같은 메뉴를 보면 층을 나눈 의미가 없다. 각자 자기 일이 있는 곳을
 * 첫 칸에 둔다 — 컨설턴트는 검토 대기함, 고객은 Screening 결과다.
 * 로그인 전에는 서비스를 평가하려는 사람이므로 소개·모델 정보만 보인다.
 *
 * guard · 로그인해야 들어갈 수 있는 메뉴. 누르면 이동하지 않고 모달을 띄운다.
 */
type Nav = { href: string; label: string; guard?: boolean };

const PUBLIC: Nav[] = [
  { href: "/", label: "서비스 소개" },
  { href: "/model", label: "모델 정보" },
];

/** 메뉴에 둘지 가르는 기준 두 개.
 *
 *   ① 특정 물질에 매여 있나 · 매여 있으면 그 물질 화면 안의 **기능**이다.
 *      검토 요청이 그렇다 — 독립 메뉴로 두면 "어느 물질이냐"를 되묻게 된다.
 *   ② 그 층의 사람이 **일로서** 들어가나 · 참고일 뿐이면 필요한 자리에서
 *      링크로 잇는다. 고객에게 모델 정보가 그렇다.
 *
 * 분석 내역은 **세 층 모두 메뉴로 둔다.**
 *   한 번 뺐다가 되돌렸다. 「내가 낸 것이라 일과 무관하다」고 보았는데,
 *   물질 등록이 세 층 메뉴에 다 있다. 등록은 메뉴로 열어 두고 그 기록은
 *   버튼 뒤에 숨기는 것은 앞뒤가 맞지 않는다.
 *   고객에게도 Screening 결과와 겹치지 않는다 — 결과는 상위 3건과 흐름,
 *   내역은 전체 표·검색·필터·CSV다. 받은편지함과 보관함의 관계다.
 */
const BY_TIER: Record<Tier, Nav[]> = {
  // 분석가 · **모델 개발자**다. 역할은 모델 개선이므로 「이 모델이 무엇을
  // 어떻게 판단했나」가 본줄기다.
  //
  // 그래서 모델 진단이 맨 앞이다. 학습 라벨은 **사람이 실제로 측정한**
  // in vitro 결과이고 5,631건 전부에 붙어 있어, 모델의 판단을 재는 기준이
  // 된다. 규제 대조는 그 다음이다 — ECHA 결론은 축이 다른 **외부 검증
  // 자료**지만 19건뿐이라 본줄기가 될 수 없다.
  analyst: [
    { href: "/errors", label: "모델 진단", guard: true },
    { href: "/model", label: "모델 정보" },
    // XAI 설계의 Level 1 (Technical XAI).
    { href: "/xai", label: "피처 기여도", guard: true },
    // 기준 ② 「일로서 들어가나」에 걸린다. 모델 진단의 ECHA 대조가
    // 보는 표를 **여기서 갈아 넣는다** — 대조할 자료를 들여오는 것이
    // 모델을 고치는 일의 앞단이다. 참고가 아니라 작업이라 메뉴로 둔다.
    // 자리는 맨 뒤다 — 자료를 바꾸는 일은 매일 하지 않는다.
    { href: "/external", label: "외부자료 연계", guard: true },
    // ECHA 대조는 모델 진단 안으로 들어갔다. 같은 질문(모델 판단 vs
    // 기준)이라 화면을 둘로 둘 이유가 없다. 주소는 살려 둔다.
    // { href: "/regulatory", label: "규제 대조", guard: true },
    // 물질 등록 · 분석 내역은 **분석가의 일이 아니다.** 분석가는 모델을
    // 개발하고 개선하는 사람이라, 물질 한 건을 판정해 보는 자리는
    // 컨설턴트·고객의 화면이다. 발표에서도 분석가에게 주는 시간은
    // 15초뿐이라 그 둘을 보여줄 자리가 없다.
    // { href: "/assess", label: "물질 등록", guard: true },
    // { href: "/history", label: "분석 내역", guard: true },
  ],
  // 컨설턴트 · 켐토피아 담당자다. 대부분 **고객이 보고서를 요청**하므로
  // 일은 「모델 결과 검토 → 보고서 작성 → 전달」로 흐른다. 그 세 화면만
  // 둔다.
  //
  // 뺀 것
  //   모델 정보 · 피처 기여도 — 최종에는 필요할 수 있으나 지금 업무
  //     흐름에 들어오지 않는다. 결과 화면에서 링크로 닿는다.
  //   검토 대기함 — 참고한 PoC 를 그대로 옮긴 화면이었다. 우리 업무
  //     흐름에 그런 단계가 없다.
  consultant: [
    { href: "/assess", label: "물질 등록", guard: true },
    { href: "/history", label: "분석 내역", guard: true },
    // 컨설턴트의 일은 **보고서로 끝난다.** 고객에게 전달하는 산출물이다.
    // 요청 내역이 곧 할 일 목록이라 이름도 「요청」으로 둔다.
    { href: "/report", label: "보고서", guard: true },
    // 컨설턴트에게도 둔다. 보고서의 「규제기관 평가」 칸에 실리는 자료가
    // 이 표라, 무엇이 실려 있고 언제 갱신됐는지를 고객에게 설명해야 하는
    // 쪽이 컨설턴트다. ECHA 자료를 받아 적어 올리는 일도 이쪽 몫이다.
    { href: "/external", label: "외부자료 연계", guard: true },
    // { href: "/queue", label: "검토 대기함", guard: true },
    // { href: "/model", label: "모델 정보" },
    // { href: "/xai", label: "피처 기여도", guard: true },
  ],
  customer: [
    // 로그인해도 **서비스 소개는 남긴다.** 고객은 이 도구를 처음 써 보러
    // 온 사람이라, 무엇을 해 주는 서비스인지 다시 볼 자리가 필요하다.
    // 분석가·컨설턴트는 매일 쓰는 업무 도구라 이 자리를 쓰지 않는다.
    { href: "/", label: "서비스 소개" },
    // 「Screening 결과」(`/brief`)를 따로 두지 않는다. 분석 내역과 **같은
    // 목록을 자르고 정렬만 바꾼** 화면이었다 — 상단 숫자까지 같은 값에
    // 이름만 달랐다. 목록은 하나로 두고 층위별로 다르게 보여 준다.
    { href: "/assess", label: "물질 등록", guard: true },
    // 같은 `/history` 지만 고객에게는 「스크리닝 결과」다. 기록을 뒤지는
    // 화면이 아니라 **다음에 무엇을 할지 정하는** 화면이기 때문이다.
    { href: "/history", label: "스크리닝 결과", guard: true },
    // 모델 정보는 **고객 메뉴에 두지 않는다.** 고객은 모델을 감사하는 사람이
    // 아니다. 「이 판단을 믿어도 되나」는 물질을 보다가 생기는 물음이라,
    // 판정 결과의 근거 절에서 링크로 잇는다.
    // { href: "/model", label: "모델 정보" },
  ],
};

/** 로그인 직후 갈 곳. 각 층의 「일거리」 화면이다. */
export const HOME_BY_TIER: Record<Tier, string> = {
  // 분석가의 일거리는 「무엇을 틀렸나」다. 모델 문서는 읽을거리지
  // 일거리가 아니라 로그인 직후의 자리로 두지 않는다.
  analyst: "/errors",
  consultant: "/",
  customer: "/history",
};

export default function Header() {
  const path = usePathname();
  const router = useRouter();
  const { user, loading, logout } = useAuth();
  const gate = useLoginGate();

  const isOn = (href: string) =>
    href === "/" ? path === "/" : path.startsWith(href);

  return (
    <header className="hdr">
      <div className="hdr-in">
        <Link href="/" className="brand">
          {/* Streamlit 판의 탭 아이콘과 같은 이모지를 그대로 쓴다.
              직접 그린 글리프보다 이쪽이 낫다는 판단이다. */}
          <div className="mk" aria-hidden>🧪</div>
          <div className="wm">EDC Screening</div>
        </Link>

        <nav className="nav">
          {(user
            ? [
                ...BY_TIER[user.tier ?? "customer"],
                // 마이페이지는 크레딧·문의를 보는 자리다. 분석가에게는
                // 둘 다 해당이 없다.
                ...(user.tier === "analyst"
                  ? []
                  : [{ href: "/account", label: "마이페이지", guard: true }]),
                ...(user.role === "admin"
                  ? [{ href: "/admin", label: "관리자", guard: true }]
                  : []),
              ]
            : PUBLIC
          ).map((n) => (
            <Link
              key={n.href}
              href={n.href}
              className={isOn(n.href) ? "on" : ""}
              onClick={(e) => {
                if (n.guard && !gate.require(n.label)) e.preventDefault();
              }}
            >
              {n.label}
            </Link>
          ))}
        </nav>

        <div className="hdr-right">
          {loading ? (
            <span className="spin" aria-label="확인 중" />
          ) : user ? (
            <>
              <div className="who">
                <b>{user.name}</b>
                {/* 크레딧 기능 보류 · 되살릴 때 아래를 푼다.
                {user.billable === false
                  ? <span className="cred">내부 사용</span>
                  : <span className="cred">크레딧 {user.credits}</span>} */}
              </div>
              <button
                className="btn btn-d btn-sm"
                onClick={async () => {
                  // 관리자 화면에서 나가면 관리자 로그인으로 돌아간다.
                  // 서비스 소개로 보내면 다시 들어오는 길을 찾아야 한다.
                  const back = path.startsWith("/admin") ? "/admin/login" : "/";
                  await logout();
                  router.push(back);
                }}
              >
                로그아웃
              </button>
            </>
          ) : (
            <Link href="/login" className="btn btn-p btn-sm">로그인</Link>
          )}
        </div>
      </div>

    </header>
  );
}
