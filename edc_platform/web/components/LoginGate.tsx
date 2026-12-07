"use client";

/** 로그인 필요 모달
 *
 * 로그인이 필요한 화면은 이동하기 전에 막는다. 눌러서 들어간 다음 "로그인이
 * 필요합니다"를 보여 주면 빈 화면을 한 번 거치게 되고, 닫아도 돌아올 곳이
 * 없다. 이동을 막고 물어본 뒤, 닫으면 보던 화면에 그대로 남는다.
 *
 * 주소창에 직접 입력해 들어온 경우는 각 화면이 자체 안내를 띄운다. 그 경우는
 * 이미 그 화면이 목적지이므로 되돌릴 이동이 없다.
 */
import { useRouter } from "next/navigation";
import {
  createContext, useCallback, useContext, useEffect, useRef, useState,
} from "react";
import { useAuth } from "./AuthProvider";

type Gate = {
  /** 통과하면 true. 막히면 모달을 띄우고 false를 돌려준다. */
  require: (label?: string) => boolean;
};

const GateContext = createContext<Gate>({ require: () => true });

/** 받침 유무로 조사를 고른다. "분석 내역은" · "마이페이지는" */
function topicParticle(word: string): string {
  const c = word.charCodeAt(word.length - 1);
  if (Number.isNaN(c) || c < 0xac00 || c > 0xd7a3) return "은(는)";
  return (c - 0xac00) % 28 ? "은" : "는";
}

export const useLoginGate = () => useContext(GateContext);

export function LoginGateProvider({ children }: { children: React.ReactNode }) {
  const { user, loading } = useAuth();
  const router = useRouter();
  const [label, setLabel] = useState<string | null>(null);
  const open = label !== null;
  const loginBtn = useRef<HTMLButtonElement | null>(null);

  const require = useCallback((what?: string) => {
    // 세션 확인 중에는 막지 않는다. 확인이 끝난 뒤 해당 화면이 처리한다.
    if (user || loading) return true;
    setLabel(what ?? "");
    return false;
  }, [user, loading]);

  useEffect(() => {
    if (!open) return;
    loginBtn.current?.focus();
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setLabel(null); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open]);

  return (
    <GateContext.Provider value={{ require }}>
      {children}
      {open ? (
        <div className="modal-bd" onClick={() => setLabel(null)}>
          <div
            className="modal"
            role="dialog"
            aria-modal="true"
            aria-labelledby="gate-t"
            onClick={(e) => e.stopPropagation()}
          >
            <h3 id="gate-t">로그인이 필요합니다</h3>
            <p>
              {label ? <b>{label}</b> : "이 기능"}
              {label ? topicParticle(label) : "은"} 계정에 귀속되는 기능입니다.
              판정 내역을 계정 단위로 관리하므로 로그인 후 이용할 수
              있습니다.
            </p>
            <div className="modal-btns">
              <button
                className="btn btn-p"
                ref={loginBtn}
                onClick={() => { setLabel(null); router.push("/login"); }}
              >
                로그인
              </button>
              <button className="btn" onClick={() => setLabel(null)}>
                닫기
              </button>
            </div>
          </div>
        </div>
      ) : null}
    </GateContext.Provider>
  );
}
