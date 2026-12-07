"use client";

/** 로그인 상태 컨텍스트
 *
 * 세션은 httpOnly 쿠키다. 웹은 토큰을 보관하지 않고 /me로 확인만 한다.
 * localStorage에 토큰을 두지 않으므로 XSS로 세션이 탈취되는 경로가 없다.
 * 새로고침을 넘기는 것도 쿠키가 알아서 한다.
 */
import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { api } from "@/lib/api";
import type { User } from "@/lib/types";

type Ctx = {
  user: User | null;
  loading: boolean;
  refresh: () => Promise<void>;
  setUser: (u: User | null) => void;
  logout: () => Promise<void>;
};

const AuthCtx = createContext<Ctx>({
  user: null, loading: true,
  refresh: async () => {}, setUser: () => {}, logout: async () => {},
});

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [loading, setLoading] = useState(true);

  const refresh = useCallback(async () => {
    try {
      const { user: u } = await api.me();
      setUser(u);
    } catch {
      setUser(null);   // 401이면 비로그인 상태다
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { void refresh(); }, [refresh]);

  const logout = useCallback(async () => {
    try { await api.logout(); } catch { /* 쿠키는 이미 만료됐을 수 있다 */ }
    setUser(null);
  }, []);

  return (
    <AuthCtx.Provider value={{ user, loading, refresh, setUser, logout }}>
      {children}
    </AuthCtx.Provider>
  );
}

export const useAuth = () => useContext(AuthCtx);
