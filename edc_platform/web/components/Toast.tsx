"use client";

/** 토스트 · 끝난 일을 알리고 사라진다
 *
 * "크레딧 +10건 지급" 같은 결과를 화면에 남겨 두면 다음 작업을 할 때까지
 * 계속 붙어 있는다. 실패는 화면에 남겨야 하지만(.err), 성공은 알리고 비키는
 * 편이 낫다.
 */
import { createContext, useCallback, useContext, useState } from "react";

type Kind = "ok" | "warn";
type Item = { id: number; text: string; kind: Kind };

const ToastCtx = createContext<(text: string, kind?: Kind) => void>(() => {});

export const useToast = () => useContext(ToastCtx);

export function ToastProvider({ children }: { children: React.ReactNode }) {
  const [items, setItems] = useState<Item[]>([]);

  const push = useCallback((text: string, kind: Kind = "ok") => {
    const id = Date.now() + Math.random();
    setItems((v) => [...v, { id, text, kind }]);
    window.setTimeout(() => {
      setItems((v) => v.filter((x) => x.id !== id));
    }, 3200);
  }, []);

  return (
    <ToastCtx.Provider value={push}>
      {children}
      <div className="toasts" aria-live="polite">
        {items.map((t) => (
          <div key={t.id} className={"toast " + t.kind}
               onClick={() => setItems((v) => v.filter((x) => x.id !== t.id))}>
            {t.text}
          </div>
        ))}
      </div>
    </ToastCtx.Provider>
  );
}
