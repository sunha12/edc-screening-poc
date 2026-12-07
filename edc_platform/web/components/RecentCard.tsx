"use client";

/** 최근 결과 카드 · 고객의 「스크리닝 결과」 화면이 쓴다.
 *
 * `ui.tsx` 에 두지 않은 이유 · 그 파일은 훅을 쓰지 않는 표시 요소만 모은
 * 곳이다. 여기는 구조 그림을 따로 받아 오느라 상태를 가진다.
 */
import Link from "next/link";
import { useEffect, useState } from "react";
import { api } from "@/lib/api";
import type { AnalysisItem } from "@/lib/types";

/** 최근 판정 한 건 · **구조를 그려서** 보여 준다.
 *
 * 왜 그림인가
 *   고객은 SMILES 를 읽지 않는다. `CC(C)(c1ccc(O)cc1)c1ccc(O)cc1` 를
 *   줄글로 깔아 두면 「내가 올린 그 물질이 맞나」를 확인할 수 없다.
 *   구조를 그려 주면 한눈에 맞다/아니다가 끝난다.
 *
 * 왜 따로 받아 오나
 *   판정 목록은 SVG 를 싣지 않는다 — 한 건에 수 KB 라 200건이면 목록이
 *   수백 KB 가 된다. 그래서 **화면에 올라온 카드만** 각자 받아 온다.
 *   실패해도 카드는 그대로 뜨고 그림 자리만 비운다.
 */
export function RecentCard({ item }: { item: AnalysisItem }) {
  const [svg, setSvg] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    api.structure(item.id)
      .then((r) => { if (alive) setSvg(r.svg); })
      .catch(() => { /* 그림이 없어도 카드는 쓸 수 있다 */ });
    return () => { alive = false; };
  }, [item.id]);

  return (
    <Link href={"/result/" + item.id} className="rcard">
      <div className="rcard__pic">
        {svg
          ? <span dangerouslySetInnerHTML={{ __html: svg }} />
          : <span className="rcard__ph" aria-hidden="true" />}
      </div>
      <div className="rcard__body">
        <b>{item.name ?? item.cas ?? item.inputValue}</b>
        <span className={"bdg " + recentChipClass(item)}>{recentChipLabel(item)}</span>
        <i>{item.createdAt.slice(0, 10)}</i>
      </div>
      <span className="rcard__go">근거 보기 →</span>
    </Link>
  );
}

function recentChipLabel(x: AnalysisItem): string {
  if (x.withheld) return "전문가 검토 필요";
  if (x.grade === "High") return "추가 검토 후보";
  if (x.grade === "Medium") return "확인 권장";
  return "우선 검토 대상 아님";
}

function recentChipClass(x: AnalysisItem): string {
  if (x.withheld) return "b-hold";
  if (x.grade === "High") return "b-high";
  if (x.grade === "Medium") return "b-med";
  return "b-low";
}
