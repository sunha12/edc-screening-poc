"use client";

/** 마이페이지 · 계정 정보 */
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { api, ApiError } from "@/lib/api";
import type { Summary } from "@/lib/types";
import { useAuth } from "@/components/AuthProvider";
import { Cards, Note, Section } from "@/components/ui";

export default function AccountPage() {
  const { user, logout } = useAuth();
  const router = useRouter();
  const [sum, setSum] = useState<Summary | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    if (!user) return;
    api.summary().then(setSum)
      .catch((e: unknown) =>
        setErr(e instanceof ApiError ? e.message : "정보를 불러올 수 없습니다."));
  }, [user]);

  if (!user) return null;

  return (
    <>
      {err ? <div className="err">{err}</div> : null}

      <Cards items={[
        /* 크레딧 기능 보류 · 되살릴 때 아래를 푼다.
        user.billable === false
          ? { t: "사용 한도", v: "제한 없음", n: "내부 사용 계정" }
          : { t: "잔여 크레딧", v: user.credits + "건", n: "판정 1건 = 크레딧 1개" }, */
        {
          t: "누적 판정", v: (sum?.total ?? 0) + "건",
          n: `High ${sum?.high ?? 0}건 · 판정 보류 ${sum?.withheld ?? 0}건`,
        },
        { t: "가입일", v: user.created_at.slice(0, 10), n: user.email },
        { t: "소속", v: user.org ?? "미입력", n: user.name },
      ]} />

      <Section label="계정" />
      <table className="rt">
        <tbody>
          <tr>
            <th style={{ width: "22%" }}>이름</th>
            <td>{user.name}</td>
          </tr>
          <tr>
            <th>이메일</th>
            <td className="mono">{user.email}</td>
          </tr>
          <tr>
            <th>소속</th>
            <td>{user.org ?? "미입력"}</td>
          </tr>
          <tr>
            <th>가입일</th>
            <td>{user.created_at.replace("T", " ")}</td>
          </tr>
          <tr>
            <th>최근 판정</th>
            <td>{sum?.last ? sum.last.slice(0, 16).replace("T", " ") : "없음"}</td>
          </tr>
        </tbody>
      </table>
      <Note>
        이름·소속 변경은 구현하지 않았습니다. 비밀번호는 왼쪽 메뉴에서 바꿀 수
        있습니다.
      </Note>

      <Section label="계정 관리" />
      <div className="row" style={{ alignItems: "center" }}>
        <button
          className="btn"
          onClick={async () => { await logout(); router.push("/"); }}
        >
          로그아웃
        </button>
        <Link href="/contact" className="btn">문의하기</Link>
        <Note>
          계정 삭제는 구현하지 않았습니다. 삭제가 필요하면 문의를 남기십시오.
        </Note>
      </div>
    </>
  );
}
