import { useMemo, useState } from 'react';
import {
  formatUs,
  getHardwareGroup,
  getStrongestComparison,
  type ReceiptCase,
  type ReceiptRecord,
} from '../data/benchmarkCatalog';
import { words, type Lang } from '../data/i18n';
import { formatSpeedup, SpeedupBar, speedupTone } from './BenchmarkCharts';

const SCALE_OPS = [
  'neg', 'abs', 'square', 'reciprocal', 'sqrt', 'exp', 'log', 'relu',
  'sigmoid', 'tanh', 'silu', 'softplus', 'add', 'sub', 'mul', 'div',
];
const BINARY_OPS = new Set(['add', 'sub', 'mul', 'div']);
const LAYOUT_OPS = ['add', 'mul', 'sigmoid', 'softplus'];

const LAYOUT_COLS = [
  { key: 'channel', label: words('Channel', '通道广播', 'Ch 放送'), desc: words('1D bias/gain broadcast across channels.', '沿通道维广播（卷积偏置、归一化缩放）。', 'チャンネル方向のブロードキャスト。') },
  { key: 'outer', label: words('Outer', '外积广播', '外積放送'), desc: words('2D outer broadcast of row and column vectors.', '行列向量外积广播。', '行と列の外積ブロードキャスト。') },
  { key: 'transpose-read', label: words('T-Read', '转置读', '転置読'), desc: words('Reads a transposed view without copying.', '不拷贝直接读取转置非连续视图。', 'コピーせず転置ビューを読み取り。') },
  { key: 'transpose-write', label: words('T-Write', '转置写', '転置書'), desc: words('Writes into a transposed buffer (tests coalescing).', '写入转置输出，考验合并访存。', '転置出力への書き込み効率を確認。') },
  { key: 'gapped', label: words('Gapped', '跨步间隔', '間隔'), desc: words('Sliced storage with gaps between elements.', '元素间带空隙的切片跨步内存。', '要素間に隙間があるスライス配置。') },
  { key: 'overlap', label: words('Overlap', '内存重叠', '重複'), desc: words('Input and view share overlapping memory.', '输入与视图共享重叠底层存储。', '入力とビューが領域を重ねて参照。') },
  { key: 'scalar-left', label: words('s ∘ x', '标量在左', '左定数'), desc: words('Scalar constant on left (1 − x).', '标量常数在左（如 1 − x）。', '左辺が定数（例: 1 − x）。') },
  { key: 'scalar-right', label: words('x ∘ s', '标量在右', '右定数'), desc: words('Scalar constant on right (x × 0.5).', '标量常数在右（如 x × 0.5）。', '右辺が定数（例: x × 0.5）。') },
];

const OP_SHORT: Record<string, Record<Lang, string>> = {
  neg: words('neg', '取反', 'neg'),
  abs: words('abs', '绝对值', 'abs'),
  square: words('square', '平方', 'square'),
  reciprocal: words('recip', '倒数', 'recip'),
  sqrt: words('sqrt', '开方', 'sqrt'),
  exp: words('exp', '指数', 'exp'),
  log: words('log', '对数', 'log'),
  relu: words('relu', 'ReLU', 'ReLU'),
  sigmoid: words('sigmoid', 'Sigmoid', 'Sigmoid'),
  tanh: words('tanh', 'Tanh', 'Tanh'),
  silu: words('silu', 'SiLU', 'SiLU'),
  softplus: words('softplus', 'Softplus', 'Softplus'),
  add: words('add', '加法', 'add'),
  sub: words('sub', '减法', 'sub'),
  mul: words('mul', '乘法', 'mul'),
  div: words('div', '除法', 'div'),
};

function heatClass(speedup: number): string {
  if (speedup < 0.95) return 'hm-under';
  if (speedup < 1.05) return 'hm-parity';
  if (speedup < 1.35) return 'hm-mid';
  if (speedup < 2.2) return 'hm-high';
  return 'hm-peak';
}

export function PointwiseHeatmap({ receipts, lang }: { receipts: ReceiptRecord[]; lang: Lang }) {
  const ordered = useMemo(
    () => [...receipts].sort((a, b) => Number(getHardwareGroup(b.device).kind === 'gpu') - Number(getHardwareGroup(a.device).kind === 'gpu')),
    [receipts],
  );
  const [selectedReceiptId, setSelectedReceiptId] = useState(ordered[0]?.id ?? '');
  const active = ordered.find(r => r.id === selectedReceiptId) ?? ordered[0];

  const byName = useMemo(() => {
    const map = new Map<string, ReceiptCase>();
    if (active) for (const c of active.cases) map.set(c.name, c);
    return map;
  }, [active]);

  const [selectedCell, setSelectedCell] = useState<string>('tiny-silu');
  const inspected = byName.get(selectedCell) ?? active?.cases[0];

  if (!active) return null;

  const renderCell = (name: string) => {
    const row = byName.get(name);
    if (!row) return <td key={name} className="hm-empty">—</td>;
    const best = getStrongestComparison(row.comparisons);
    const isSel = inspected?.name === name;
    return (
      <td key={name}>
        <button
          type="button"
          className={`hm-cell ${heatClass(best.speedup)}${isSel ? ' selected' : ''}`}
          onClick={() => setSelectedCell(name)}
          title={`${name}: ${formatUs(row.fastAudioUs)} vs ${best.mode} ${formatUs(best.otherUs)} (${formatSpeedup(best.speedup)})`}
        >
          <span>{formatSpeedup(best.speedup)}</span>
        </button>
      </td>
    );
  };

  const inspectedStrongest = inspected ? getStrongestComparison(inspected.comparisons) : null;
  const maxCompUs = inspected ? Math.max(inspected.fastAudioUs, ...inspected.comparisons.map(c => c.otherUs)) : 1;

  return (
    <div className="heatmap-shell">
      <div className="heatmap-head">
        <div>
          <h3>{words('56-case Pointwise & Layout Matrix', '56 项基础算子与内存布局热力图', '56 ケース要素演算・メモリ配置ヒートマップ')[lang]}</h3>
          <p className="chart-note">
            {words(
              'Each cell shows speedup vs the strongest compatible PyTorch mode. Click any cell to inspect exact latencies across all modes.',
              '每个格子代表相对最强 PyTorch 模式的加速比；点击任意格子即可展开该项在全部模式下的精确耗时。',
              '各セルは最強の PyTorch モードに対する速度比です。セルをクリックすると全モードの時間を比較できます。',
            )[lang]}
          </p>
        </div>
        <div className="choices" role="group" aria-label={words('Heatmap hardware', '热力图硬件', 'ヒートマップ機器')[lang]}>
          {ordered.map(r => (
            <button
              key={r.id}
              type="button"
              aria-pressed={r.id === active.id}
              onClick={() => setSelectedReceiptId(r.id)}
            >
              {getHardwareGroup(r.device).label}
            </button>
          ))}
        </div>
      </div>

      <div className="hm-legend" aria-hidden="true">
        <span><i className="hm-under" />&lt; 0.95×</span>
        <span><i className="hm-parity" />0.95–1.05×</span>
        <span><i className="hm-mid" />1.05–1.35×</span>
        <span><i className="hm-high" />1.35–2.2×</span>
        <span><i className="hm-peak" />2.2×+</span>
      </div>

      <div className="heatmap-grids">
        <div className="hm-panel">
          <h4>{words('A · Contiguous scale (Tiny vs Bulk)', 'A · 连续内存规模（小张量 vs 大张量）', 'A · 連続メモリ規模（極小 vs 大）')[lang]}</h4>
          <p className="chart-note">
            {words(
              'Tiny tests dispatch overhead; Bulk tests steady-state SIMD / VRAM bandwidth.',
              '小张量主要测内核启动调度开销；大张量主要测稳态带宽与 SIMD 吞吐。',
              '極小は起動遅延、大は定常帯域・SIMD 性能を測定します。',
            )[lang]}
          </p>
          <div className="table-scroll">
            <table className="hm-table">
              <thead>
                <tr>
                  <th>{words('Op', '算子', '演算')[lang]}</th>
                  <th>{words('Tiny', '小张量', '極小')[lang]}</th>
                  <th>{words('Bulk', '大张量', '大')[lang]}</th>
                </tr>
              </thead>
              <tbody>
                {SCALE_OPS.map(op => (
                  <tr key={op} className={op === 'add' ? 'hm-divider' : undefined}>
                    <th>
                      <span className="hm-op-name">{OP_SHORT[op]?.[lang] ?? op}</span>
                      <small>{BINARY_OPS.has(op) ? words('2-in', '二元', '二項')[lang] : words('1-in', '一元', '単項')[lang]}</small>
                    </th>
                    {renderCell(`tiny-${op}`)}
                    {renderCell(`bulk-${op}`)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="hm-panel">
          <h4>{words('B · Non-contiguous & broadcast layouts', 'B · 非连续与广播布局体检', 'B · 非連続・ブロードキャスト配置')[lang]}</h4>
          <p className="chart-note">
            {words(
              'Representative binary (add, mul) and nonlinear unary (sigmoid, softplus) ops under tricky memory views.',
              '代表性二元（加/乘）与非线性一元（Sigmoid/Softplus）算子在复杂视图下的表现。',
              '代表的な二項・非線形演算が複雑なビュー配置でどう振る舞うかを示します。',
            )[lang]}
          </p>
          <div className="table-scroll">
            <table className="hm-table hm-table-wide">
              <thead>
                <tr>
                  <th>{words('Op', '算子', '演算')[lang]}</th>
                  {LAYOUT_COLS.map(col => (
                    <th key={col.key} title={col.desc[lang]}>{col.label[lang]}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {LAYOUT_OPS.map(op => (
                  <tr key={op} className={op === 'sigmoid' ? 'hm-divider' : undefined}>
                    <th><span className="hm-op-name">{OP_SHORT[op]?.[lang] ?? op}</span></th>
                    {LAYOUT_COLS.map(col => renderCell(`${col.key}-${op}`))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="hm-col-notes">
            {LAYOUT_COLS.map(col => (
              <span key={col.key}><b>{col.label[lang]}</b> {col.desc[lang]}</span>
            ))}
          </div>
        </div>
      </div>

      {inspected && inspectedStrongest && (
        <div className="hm-inspector">
          <div className="hm-inspector-head">
            <div>
              <span className="eyebrow">{getHardwareGroup(active.device).label} · FP32 · {active.measuredAt}</span>
              <h4><code>{inspected.name}</code></h4>
            </div>
            <div className="hm-inspector-stat">
              <strong className={`tone-${speedupTone(inspectedStrongest.speedup)}`}>
                {formatSpeedup(inspectedStrongest.speedup)}
              </strong>
              <small>{words('vs strongest PyTorch', '对比最强 PyTorch', '対 最強 PyTorch')[lang]}</small>
            </div>
          </div>
          <div className="comp-bars">
            <div className="comp-bar-row is-native">
              <span className="comp-bar-label">fast-audio</span>
              <span className="comp-bar-track">
                <i className="native-bar" style={{ width: `${(inspected.fastAudioUs / maxCompUs) * 100}%` }} />
              </span>
              <span className="comp-bar-val">{formatUs(inspected.fastAudioUs)}</span>
              <span className="comp-bar-sp">—</span>
            </div>
            {[...inspected.comparisons]
              .sort((a, b) => a.otherUs - b.otherUs)
              .map((comp, idx) => (
                <div key={comp.mode + idx} className={`comp-bar-row${idx === 0 ? ' is-strongest' : ''}`}>
                  <span className="comp-bar-label">
                    {comp.mode}
                    {idx === 0 && <em>{words('strongest', '最强', '最強')[lang]}</em>}
                  </span>
                  <span className="comp-bar-track">
                    <i className="torch-bar" style={{ width: `${(comp.otherUs / maxCompUs) * 100}%` }} />
                  </span>
                  <span className="comp-bar-val">{formatUs(comp.otherUs)}</span>
                  <span className="comp-bar-sp">
                    <SpeedupBar speedup={comp.speedup} scaleMax={12} />
                    <b className={comp.speedup < 0.95 ? 'under' : undefined}>{formatSpeedup(comp.speedup)}</b>
                  </span>
                </div>
              ))}
          </div>
        </div>
      )}
    </div>
  );
}
