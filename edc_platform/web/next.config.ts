import type { NextConfig } from "next";

/** API를 같은 출처로 프록시한다.
 *
 * 브라우저가 :3000만 바라보게 만들어 CORS와 SameSite 쿠키 문제를 없앤다.
 * localhost:3000 → 127.0.0.1:4000 은 cross-site이므로 SameSite=Lax 쿠키가
 * fetch에 실리지 않는다. 로그인은 되는데 이후 요청이 401이 되는 원인이었다.
 *
 * 운영에서도 리버스 프록시로 같은 구조를 쓴다. 단일 도메인 아래
 * /api/* 를 API 서버로 보내면 된다.
 */
const API_TARGET = process.env.API_TARGET ?? "http://127.0.0.1:4000";

const config: NextConfig = {
  reactStrictMode: true,
  // 모노레포 안에 lockfile이 여러 개라 루트 추론 경고가 난다. 명시한다.
  outputFileTracingRoot: import.meta.dirname,
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${API_TARGET}/:path*` }];
  },

  /** Ketcher(구조 편집기) 대응
   *
   * ketcher-core는 paper를 쓰는데, paper 배포본에는 Node 전용 경로(jsdom·canvas)와
   * PaperScript 컴파일러(acorn)가 함께 들어 있다. 우리는 브라우저에서 그리기만
   * 하므로 셋 다 필요 없는데 webpack이 require 문을 정적으로 따라가 실패한다.
   * false 별칭으로 무시시킨다.
   */
  webpack: (cfg) => {
    cfg.resolve.alias = {
      ...cfg.resolve.alias,
      jsdom: false, canvas: false, acorn: false,
    };
    return cfg;
  },
};

export default config;
