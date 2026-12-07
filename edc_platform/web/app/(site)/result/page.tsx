"use client";

/** 판정 결과 · id 없는 주소를 받아 최신 판정으로 보낸다
 *
 * 이 화면은 헤더 메뉴에 올리지 않는다. 판정 1건에 딸린 결과 화면이므로
 * 물질 등록의 판정 실행 직후, 또는 분석 내역의 열기로 들어오는 것이 맞다.
 * 이 파일은 /result · /report 를 직접 입력했을 때 404를 내지 않기 위한
 * 보조 경로다.
 */
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { api } from "@/lib/api";
import { useAuth } from "@/components/AuthProvider";
import { PageTitle } from "@/components/ui";

export default function LatestResultPage() {
  const { user, loading } = useAuth();
  const router = useRouter();
  const [state, setState] = useState<"wait" | "empty" | "error">("wait");

  useEffect(() => {
    if (loading || !user) return;
    api.analyses({ limit: 1 })
      .then((r) => {
        const last = r.items[0];
        if (last) router.replace("/result/" + last.id);
        else setState("empty");
      })
      .catch(() => setState("error"));
  }, [user, loading, router]);

  if (loading || (user && state === "wait")) {
    return <div className="center"><span className="spin" /> 최근 판정을 찾는 중</div>;
  }

  if (!user) {
    return (
      <>
        <PageTitle title="판정 결과" sub="로그인이 필요합니다" />
        <Link href="/login" className="btn btn-p">로그인</Link>
      </>
    );
  }

  if (state === "error") {
    return (
      <>
        <PageTitle title="판정 결과" sub="내역을 불러올 수 없습니다" />
        <div className="err">API 서버가 실행 중인지 확인하십시오.</div>
        <Link href="/history" className="btn">분석 내역으로</Link>
      </>
    );
  }

  return (
    <>
      <PageTitle title="판정 결과" sub="아직 판정한 물질이 없습니다" />
      <div className="info">
        판정을 실행하면 이 화면에서 등급 · Risk Flag · 적용범위 · 유사물질 ·
        불확실성을 확인합니다. 지난 결과는 분석 내역에서 다시 열 수 있습니다.
      </div>
      <div className="row">
        <Link href="/assess" className="btn btn-p">물질 판정하기</Link>
        <Link href="/history" className="btn">분석 내역</Link>
      </div>
    </>
  );
}
