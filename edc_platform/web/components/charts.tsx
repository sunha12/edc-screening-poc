/** 목록·요약용 클라이언트 차트
 *
 * 판정 화면의 Radar·분포·게이지는 모델 서비스가 SVG로 만들어 준다.
 * 학습셋 분포를 읽어야 하고 보고서에도 같은 그림이 들어가기 때문이다.
 *
 * 반면 내역 목록의 미니 히트맵과 요약 도넛은 저장된 숫자만으로 그릴 수 있다.
 * 행마다 모델을 호출하면 목록 한 번에 수십 번 왕복하므로 여기서 그린다.
 * 색은 globals.css 의 등급 토큰과 같은 값을 쓴다 — SVG 라 var() 를 쓸 수 없는
 * 자리가 있어 여기에 상수로 둔다. 한쪽만 고치면 화면과 차트가 어긋난다.
 */

const RED = "#db3e4d";    /* --high  */
const GREEN = "#36a793";  /* --low   */
const MUTED = "#9ba5b7";  /* --muted */
const INK = "#030711";    /* --ink   */

const GRADE_FILL: Record<string, string> = {
  High: RED,
  Medium: "#f79d25",      /* --med  */
  Low: GREEN,
  "판정 보류": "#23bec7",  /* --hold */
};

/** NR 5종을 한 행에 압축한다. 숫자 나열보다 위아래로 훑는 속도가 빠르다. */
export function MiniHeatmap({
  values, labels, muted, cell = 17,
}: {
  values: number[];
  labels: string[];
  muted?: boolean;
  cell?: number;
}) {
  const gap = 2;
  const w = values.length * (cell + gap);
  return (
    <svg viewBox={`0 0 ${w} ${cell + 12}`} width={w} height={cell + 12}
         style={{ display: "block" }}>
      {values.map((raw, i) => {
        const v = Math.max(0, Math.min(1, raw));
        const color = muted ? MUTED : v >= 0.5 ? RED : GREEN;
        const op = muted
          ? 0.15 + 0.5 * v
          : 0.18 + 0.82 * (v >= 0.5 ? v : (1 - v) * 0.5);
        return (
          <g key={labels[i]}>
            <rect x={i * (cell + gap)} y={0} width={cell} height={cell} rx={2}
                  fill={color} opacity={op.toFixed(2)} />
            <text x={i * (cell + gap) + cell / 2} y={cell + 9} fontSize={8.5}
                  fill={MUTED} textAnchor="middle">{labels[i]}</text>
          </g>
        );
      })}
    </svg>
  );
}

/** 등급 분포 도넛 */
export function Donut({
  counts, size = 190, hole = 0.58,
}: {
  counts: Record<string, number>;
  size?: number;
  hole?: number;
}) {
  const entries = Object.entries(counts).filter(([, n]) => n > 0);
  const total = entries.reduce((s, [, n]) => s + n, 0);
  if (!total) return null;

  const cx = size / 2;
  const cy = size / 2;
  const r = size / 2 - 6;
  let ang = -Math.PI / 2;

  const arcs = entries.map(([name, n]) => {
    const sweep = (2 * Math.PI * n) / total;
    const x1 = cx + r * Math.cos(ang);
    const y1 = cy + r * Math.sin(ang);
    const x2 = cx + r * Math.cos(ang + sweep);
    const y2 = cy + r * Math.sin(ang + sweep);
    const large = sweep > Math.PI ? 1 : 0;
    ang += sweep;
    return {
      name,
      d: `M ${cx} ${cy} L ${x1.toFixed(2)} ${y1.toFixed(2)} `
        + `A ${r} ${r} 0 ${large} 1 ${x2.toFixed(2)} ${y2.toFixed(2)} Z`,
      fill: GRADE_FILL[name] ?? MUTED,
    };
  });

  return (
    <svg viewBox={`0 0 ${size} ${size}`} width={size} height={size}>
      {arcs.map((a) => <path key={a.name} d={a.d} fill={a.fill} />)}
      <circle cx={cx} cy={cy} r={r * hole} fill="#fff" />
      <text x={cx} y={cy - 3} fontSize={23} fontWeight={700} fill={INK}
            textAnchor="middle">{total}</text>
      <text x={cx} y={cy + 13} fontSize={11} fill={MUTED}
            textAnchor="middle">물질</text>
    </svg>
  );
}

/** 도넛 범례 */
export function Legend({ counts }: { counts: Record<string, number> }) {
  return (
    <div style={{ display: "flex", gap: 12, flexWrap: "wrap", fontSize: "var(--fs-sm)" }}>
      {Object.entries(counts).filter(([, n]) => n > 0).map(([name, n]) => (
        <span key={name} style={{ display: "flex", alignItems: "center", gap: 5 }}>
          <i style={{
            width: 10, height: 10, borderRadius: 3,
            background: GRADE_FILL[name] ?? MUTED, display: "inline-block",
          }} />
          {name} {n}건
        </span>
      ))}
    </div>
  );
}
