import { words, type Lang } from '../data/i18n';

const LOG_MIN = Math.log10(0.5);
const LOG_MAX = Math.log10(45);

function toPct(speedup: number): number {
  const clamped = Math.max(0.5, Math.min(45, speedup));
  return ((Math.log10(clamped) - LOG_MIN) / (LOG_MAX - LOG_MIN)) * 100;
}

export function speedupTone(speedup: number): 'under' | 'parity' | 'fast' | 'blazing' {
  if (speedup < 0.95) return 'under';
  if (speedup < 1.08) return 'parity';
  if (speedup < 2.0) return 'fast';
  return 'blazing';
}

export function formatSpeedup(speedup: number): string {
  if (speedup >= 10) return `${speedup.toFixed(1)}×`;
  return `${speedup.toFixed(2)}×`;
}

/** Compact log-scale range strip for capability overview cards. */
export function SpeedupStrip({ min, geo, max }: { min: number; geo: number; max: number }) {
  const xMin = toPct(min);
  const xGeo = toPct(geo);
  const xMax = toPct(max);
  const xOne = toPct(1.0);
  const xFloor = toPct(0.95);
  return (
    <div className="speedup-strip" aria-hidden="true">
      <div className="strip-track">
        <span className="strip-tick floor" style={{ left: `${xFloor}%` }} />
        <span className="strip-tick one" style={{ left: `${xOne}%` }} />
        <span
          className={`strip-range tone-${speedupTone(geo)}`}
          style={{ left: `${xMin}%`, width: `${Math.max(1.5, xMax - xMin)}%` }}
        />
        <span className="strip-dot endpoint" style={{ left: `${xMin}%` }} />
        <span className="strip-dot endpoint" style={{ left: `${xMax}%` }} />
        <span className={`strip-dot geo tone-${speedupTone(geo)}`} style={{ left: `${xGeo}%` }} />
      </div>
      <div className="strip-axis">
        <span>0.5×</span>
        <span style={{ left: `${xOne}%` }} className="axis-one">1×</span>
        <span>40×+</span>
      </div>
    </div>
  );
}

/** Horizontal bar anchored at 1× on a log scale for individual cases. */
export function SpeedupBar({ speedup, scaleMax = 20 }: { speedup: number; scaleMax?: number }) {
  const minLog = Math.log10(0.4);
  const maxLog = Math.log10(Math.max(4, scaleMax));
  const pos = (v: number) => {
    const c = Math.max(0.4, Math.min(Math.max(4, scaleMax), v));
    return ((Math.log10(c) - minLog) / (maxLog - minLog)) * 100;
  };
  const xOne = pos(1.0);
  const xFloor = pos(0.95);
  const xVal = pos(speedup);
  const left = Math.min(xOne, xVal);
  const width = Math.max(1.5, Math.abs(xVal - xOne));
  const tone = speedupTone(speedup);
  return (
    <div className="speedup-meter" aria-hidden="true">
      <span className="meter-floor" style={{ left: `${xFloor}%` }} />
      <span className="meter-one" style={{ left: `${xOne}%` }} />
      <span className={`meter-fill tone-${tone}`} style={{ left: `${left}%`, width: `${width}%` }} />
      <span className={`meter-head tone-${tone}`} style={{ left: `${xVal}%` }} />
    </div>
  );
}

/** Progress gauge comparing measured GB/s against physical memcpy ceiling. */
export function BandwidthBar({ gbps, ceilingGbps, lang }: { gbps: number; ceilingGbps?: number | null; lang: Lang }) {
  const pct = ceilingGbps && ceilingGbps > 0 ? Math.min(100, (gbps / ceilingGbps) * 100) : null;
  const overL2 = ceilingGbps && ceilingGbps > 0 && gbps > ceilingGbps * 1.02;
  return (
    <span className="diag-chip diag-bw">
      <span className="diag-label">{words('Bandwidth', '带宽', '帯域')[lang]}</span>
      <b>{gbps >= 100 ? gbps.toFixed(0) : gbps.toFixed(1)} GB/s</b>
      {pct !== null && (
        <>
          <span className="mini-gauge" aria-hidden="true">
            <i style={{ width: `${pct}%` }} className={overL2 || pct >= 70 ? 'hot' : undefined} />
          </span>
          <small>
            {overL2
              ? words('L2-hot > DRAM ceiling', '命中 L2 缓存 > 显存上限', 'L2 キャッシュ効果')[lang]
              : `${Math.round(pct)}% ${words('of ceiling', '物理上限', '上限比')[lang]}`}
          </small>
        </>
      )}
    </span>
  );
}
