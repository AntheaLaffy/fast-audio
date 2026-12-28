import { useMemo, useState } from 'react';
import {
  Archive,
  ArrowLeft,
  AudioWaveform,
  ChevronDown,
  Cpu,
  Database,
  Download,
  Gauge,
  Grid2x2,
  Layers,
  Search,
  Sparkles,
  Zap,
} from 'lucide-react';
import rawBundle from '../data/benchmarkReceipts.json';
import {
  CAPABILITIES,
  CAPABILITY_MAP,
  classifyCase,
  describeCase,
  formatBytes,
  formatUs,
  geomean,
  getHardwareGroup,
  getStrongestComparison,
  type BenchmarkBundle,
  type CapabilityId,
  type ComparisonEntry,
  type ReceiptCase,
  type ReceiptRecord,
} from '../data/benchmarkCatalog';
import { words, type Lang } from '../data/i18n';
import { BandwidthBar, formatSpeedup, SpeedupBar, SpeedupStrip, speedupTone } from './BenchmarkCharts';
import { PointwiseHeatmap } from './PointwiseHeatmap';

const bundle = rawBundle as unknown as BenchmarkBundle;
const receipts = bundle.receipts;
const archived = bundle.archived ?? [];
const historyMap = bundle.history ?? {};

type ExplorerMode = 'capability' | 'hardware' | 'receipts';
type SortMode = 'default' | 'speedup-desc' | 'speedup-asc' | 'latency-asc';
type ReceiptSortMode = 'newest' | 'id' | 'device' | 'geomean-desc' | 'min-asc' | 'cases-desc';
type ReceiptSeries = 'all' | 'phase-a' | 'b1' | 'b2' | 'b3' | 'foundation' | 'pointwise';

function receiptSeriesOf(id: string): Exclude<ReceiptSeries, 'all'> {
  if (/^a[0-6]-/.test(id)) return 'phase-a';
  if (id.startsWith('b1-')) return 'b1';
  if (id.startsWith('b2-')) return 'b2';
  if (id.startsWith('b3-')) return 'b3';
  if (id.startsWith('foundation-')) return 'foundation';
  return 'pointwise';
}

interface FlatCase {
  key: string;
  receipt: ReceiptRecord;
  row: ReceiptCase;
  capability: CapabilityId;
  hwKey: string;
  hwLabel: string;
  hwKind: 'gpu' | 'cpu';
  strongest: ComparisonEntry;
  precisionTag: string;
  prevSpeedup?: number;
  prevDate?: string;
}

const CAP_ICON: Record<CapabilityId, typeof Zap> = {
  training: Sparkles,
  'audio-dsp': AudioWaveform,
  attention: Layers,
  matmul: Zap,
  indexing: Database,
  'precision-layout': Grid2x2,
};

function precisionBadge(caseName: string, strongest: ComparisonEntry): string {
  const n = caseName.toLowerCase();
  if (n.includes('complex')) return 'Complex64';
  if (n.includes('bf16') || strongest.precision.includes('bf16')) return 'BF16';
  if (n.includes('f16') || n.includes('fp16') || strongest.precision.includes('fp16')) return 'FP16';
  return 'FP32';
}

function receiptToCsv(receipt: ReceiptRecord): string {
  const header =
    'case,kind,fast_audio_us,comparator_mode,comparator_us,comparator_over_fast_audio,p95_us,p99_us,throughput_gbps,throughput_tflops,workspace_bytes,tracked_bytes,measured_at,commit,protocol_id,device,source,source_sha256,source_retained';
  const rows = receipt.cases.flatMap(row =>
    row.comparisons.map(comp => {
      const diag = row.diagnostics ?? {};
      return [
        row.name,
        row.kind,
        row.fastAudioUs,
        comp.mode,
        comp.otherUs,
        comp.speedup.toFixed(4),
        diag.p95Us ?? '',
        diag.p99Us ?? '',
        diag.gbps ?? '',
        diag.tflops ?? '',
        diag.workspaceBytes ?? '',
        diag.trackedBytes ?? '',
        receipt.measuredAt,
        receipt.commit,
        receipt.protocolId,
        receipt.device,
        receipt.source,
        receipt.sourceSha256,
        receipt.sourceRetained,
      ]
        .map(v => `"${String(v).replaceAll('"', '""')}"`)
        .join(',');
    }),
  );
  return [header, ...rows].join('\n') + '\n';
}

function computeStats(items: { speedup: number }[]) {
  if (items.length === 0) return { min: 1, geo: 1, max: 1, fails: 0 };
  const vals = items.map(i => i.speedup);
  return {
    min: Math.min(...vals),
    geo: geomean(vals),
    max: Math.max(...vals),
    fails: vals.filter(v => v < 0.95).length,
  };
}

export function ReceiptBenchmarks({ lang }: { lang: Lang }) {
  const [mode, setMode] = useState<ExplorerMode>('capability');
  const [activeCap, setActiveCap] = useState<CapabilityId | null>(null);
  const [activeHw, setActiveHw] = useState<string | null>(null);
  const [activeReceiptId, setActiveReceiptId] = useState<string | null>(null);
  const [query, setQuery] = useState('');
  const [hwFilter, setHwFilter] = useState<string>('all');
  const [precFilter, setPrecFilter] = useState<string>('all');
  const [sortBy, setSortBy] = useState<SortMode>('default');
  const [receiptSort, setReceiptSort] = useState<ReceiptSortMode>('newest');
  const [receiptSeries, setReceiptSeries] = useState<ReceiptSeries>('all');
  const [receiptHw, setReceiptHw] = useState<string>('all');
  const [showDiag, setShowDiag] = useState(false);
  const [expandedKey, setExpandedKey] = useState<string | null>(null);
  const [expandedArchiveId, setExpandedArchiveId] = useState<string | null>(null);

  const flatCases = useMemo<FlatCase[]>(() => {
    const out: FlatCase[] = [];
    for (const receipt of receipts) {
      const hw = getHardwareGroup(receipt.device);
      const priorRun = historyMap[receipt.id]?.[0];
      for (const row of receipt.cases) {
        const strongest = getStrongestComparison(row.comparisons);
        const prev = priorRun?.cases[row.name];
        out.push({
          key: `${receipt.id}::${row.name}`,
          receipt,
          row,
          capability: classifyCase(receipt.id, row.name, row.kind),
          hwKey: hw.key,
          hwLabel: hw.label,
          hwKind: hw.kind,
          strongest,
          precisionTag: precisionBadge(row.name, strongest),
          prevSpeedup: prev?.speedup,
          prevDate: priorRun?.measuredAt,
        });
      }
    }
    return out;
  }, []);

  const deviceCeilings = useMemo(() => {
    const map = new Map<string, { label: string; kind: 'gpu' | 'cpu'; gbps: number }>();
    for (const r of receipts) {
      if (r.ceilingGbps && r.ceilingGbps > 0) {
        const hw = getHardwareGroup(r.device);
        const prev = map.get(hw.key);
        if (!prev || r.ceilingGbps > prev.gbps) {
          map.set(hw.key, { label: hw.label, kind: hw.kind, gbps: r.ceilingGbps });
        }
      }
    }
    return [...map.entries()].sort((a, b) => b[1].gbps - a[1].gbps);
  }, []);

  const deviceCeilingByKey = useMemo(
    () => new Map(deviceCeilings.map(([key, info]) => [key, info.gbps])),
    [deviceCeilings],
  );

  const globalStats = useMemo(() => computeStats(flatCases.map(c => c.strongest)), [flatCases]);
  const allHardware = useMemo(() => {
    const grouped = new Map<string, { key: string; label: string; kind: 'gpu' | 'cpu'; vendor: string; items: FlatCase[]; ceiling?: number; receipts: Set<string> }>();
    for (const item of flatCases) {
      const hw = getHardwareGroup(item.receipt.device);
      let entry = grouped.get(hw.key);
      if (!entry) {
        entry = { ...hw, items: [], receipts: new Set() };
        grouped.set(hw.key, entry);
      }
      entry.items.push(item);
      entry.receipts.add(item.receipt.id);
      if (item.receipt.ceilingGbps && (!entry.ceiling || item.receipt.ceilingGbps > entry.ceiling)) {
        entry.ceiling = item.receipt.ceilingGbps;
      }
    }
    return [...grouped.values()].sort((a, b) => {
      if (a.kind !== b.kind) return a.kind === 'gpu' ? -1 : 1;
      return b.items.length - a.items.length;
    });
  }, [flatCases]);

  const receiptStatsMap = useMemo(() => {
    const map = new Map<string, ReturnType<typeof computeStats>>();
    for (const r of receipts) {
      map.set(r.id, computeStats(r.cases.map(row => getStrongestComparison(row.comparisons))));
    }
    return map;
  }, []);

  const visibleReceipts = useMemo(() => {
    const filtered = receipts.filter(r => {
      if (receiptSeries !== 'all' && receiptSeriesOf(r.id) !== receiptSeries) return false;
      if (receiptHw !== 'all') {
        const hw = getHardwareGroup(r.device);
        if (receiptHw === 'gpu' || receiptHw === 'cpu') {
          if (hw.kind !== receiptHw) return false;
        } else if (hw.key !== receiptHw) {
          return false;
        }
      }
      return true;
    });
    if (receiptSort === 'id') return filtered;
    const byDateDesc = (a: ReceiptRecord, b: ReceiptRecord) =>
      (b.measuredAtIso ?? b.measuredAt).localeCompare(a.measuredAtIso ?? a.measuredAt) || a.id.localeCompare(b.id);
    if (receiptSort === 'newest') return [...filtered].sort(byDateDesc);
    if (receiptSort === 'device') {
      return [...filtered].sort((a, b) => {
        const ha = getHardwareGroup(a.device);
        const hb = getHardwareGroup(b.device);
        if (ha.kind !== hb.kind) return ha.kind === 'gpu' ? -1 : 1;
        return ha.label.localeCompare(hb.label) || byDateDesc(a, b);
      });
    }
    if (receiptSort === 'geomean-desc') {
      return [...filtered].sort((a, b) => (receiptStatsMap.get(b.id)?.geo ?? 0) - (receiptStatsMap.get(a.id)?.geo ?? 0) || a.id.localeCompare(b.id));
    }
    if (receiptSort === 'min-asc') {
      return [...filtered].sort((a, b) => (receiptStatsMap.get(a.id)?.min ?? 99) - (receiptStatsMap.get(b.id)?.min ?? 99) || a.id.localeCompare(b.id));
    }
    return [...filtered].sort((a, b) => b.cases.length - a.cases.length || byDateDesc(a, b));
  }, [receiptSort, receiptSeries, receiptHw, receiptStatsMap]);

  const pointwiseReceipts = useMemo(
    () => receipts.filter(r => r.id.startsWith('pointwise-v2-')),
    [],
  );

  const normalizedQuery = query.trim().toLowerCase();
  const isDrilledIn = Boolean(activeCap || activeHw || activeReceiptId || normalizedQuery);

  const drillItems = useMemo(() => {
    let base = flatCases;
    if (activeReceiptId) base = base.filter(c => c.receipt.id === activeReceiptId);
    else if (activeCap) base = base.filter(c => c.capability === activeCap);
    else if (activeHw) base = base.filter(c => c.hwKey === activeHw);

    if (normalizedQuery) {
      base = base.filter(c => {
        const desc = describeCase(c.row.name, c.row.kind, lang);
        const cap = CAPABILITY_MAP[c.capability];
        return (
          c.row.name.toLowerCase().includes(normalizedQuery) ||
          desc.title.toLowerCase().includes(normalizedQuery) ||
          desc.note.toLowerCase().includes(normalizedQuery) ||
          c.hwLabel.toLowerCase().includes(normalizedQuery) ||
          c.receipt.device.toLowerCase().includes(normalizedQuery) ||
          c.receipt.suite.toLowerCase().includes(normalizedQuery) ||
          cap.title[lang].toLowerCase().includes(normalizedQuery) ||
          c.precisionTag.toLowerCase().includes(normalizedQuery)
        );
      });
    }
    return base;
  }, [flatCases, activeReceiptId, activeCap, activeHw, normalizedQuery, lang]);

  // Inside precision-layout without search, hide raw 56×2 pointwise rows from the bar list because PointwiseHeatmap visualizes them cleanly.
  const showHeatmap =
    (activeCap === 'precision-layout' || (activeReceiptId?.startsWith('pointwise-v2-') ?? false)) &&
    !normalizedQuery;
  const visibleRowsBase = useMemo(
    () => (showHeatmap ? drillItems.filter(c => !c.receipt.id.startsWith('pointwise-v2-')) : drillItems),
    [drillItems, showHeatmap],
  );

  const availHwFilters = useMemo(
    () => [...new Map(visibleRowsBase.map(c => [c.hwKey, c.hwLabel])).entries()],
    [visibleRowsBase],
  );
  const availPrecFilters = useMemo(
    () => [...new Set(visibleRowsBase.map(c => c.precisionTag))],
    [visibleRowsBase],
  );

  const filteredRows = useMemo(() => {
    const out = visibleRowsBase.filter(c => {
      if (hwFilter !== 'all' && c.hwKey !== hwFilter) return false;
      if (precFilter !== 'all' && c.precisionTag !== precFilter) return false;
      return true;
    });
    if (sortBy === 'speedup-desc') return [...out].sort((a, b) => b.strongest.speedup - a.strongest.speedup);
    if (sortBy === 'speedup-asc') return [...out].sort((a, b) => a.strongest.speedup - b.strongest.speedup);
    if (sortBy === 'latency-asc') return [...out].sort((a, b) => a.row.fastAudioUs - b.row.fastAudioUs);
    return out;
  }, [visibleRowsBase, hwFilter, precFilter, sortBy]);

  const activeReceipt = activeReceiptId ? receipts.find(r => r.id === activeReceiptId) ?? null : null;
  const activeCapMeta = activeCap ? CAPABILITY_MAP[activeCap] : null;
  const activeHwMeta = activeHw ? allHardware.find(h => h.key === activeHw) ?? null : null;

  function resetDrill(nextMode?: ExplorerMode) {
    if (nextMode) setMode(nextMode);
    setActiveCap(null);
    setActiveHw(null);
    setActiveReceiptId(null);
    setHwFilter('all');
    setPrecFilter('all');
    setSortBy('default');
    setExpandedKey(null);
    setQuery('');
  }

  const drillStats = useMemo(() => computeStats(drillItems.map(c => c.strongest)), [drillItems]);
  const scaleMax = useMemo(
    () => Math.min(45, Math.max(6, Math.ceil(Math.max(1, ...filteredRows.map(r => r.strongest.speedup))))),
    [filteredRows],
  );

  return (
    <div className="bench-explorer">
      {/* Compact Hero Summary */}
      <section className="bench-hero">
        <div className="bench-hero-copy">
          <span className="eyebrow">
            <span />
            {words('Verified measurement suite', '已验证实测数据总览', '検証済みベンチマーク一覧')[lang]}
          </span>
          <h2>
            {words(
              'Every operator, grouped by what it actually does in audio AI',
              '按“音频 AI 里的真实作用”重新分组，一眼看懂快在哪里',
              '音声 AI での役割ごとに整理した、ひと目でわかる実測データ',
            )[lang]}
          </h2>
          <p>
            {words(
              'Every case is scored against the strongest compatible PyTorch mode (eager, compile, CUDA Graph, flash, flex_attention, or cuDNN). No averages hide a slow case.',
              '每一项都直接对比最强兼容的 PyTorch 模式（eager / compile / CUDA Graph / flash / flex_attention / cuDNN），绝不用平均数掩盖单项短板。',
              '全ケースを最強の PyTorch モード（eager / compile / CUDA Graph / flash / flex_attention / cuDNN）と比較し、平均値で遅いケースを隠しません。',
            )[lang]}
          </p>
        </div>
        <dl className="bench-kpis">
          <div>
            <dt>{words('Capabilities', '能力分组', '機能グループ')[lang]}</dt>
            <dd>{CAPABILITIES.length}</dd>
          </div>
          <div>
            <dt>{words('Devices', '实测硬件', '検証機器')[lang]}</dt>
            <dd>{allHardware.length}</dd>
          </div>
          <div>
            <dt>{words('Workloads', '已发布用例', '公開ケース')[lang]}</dt>
            <dd>{flatCases.length}</dd>
          </div>
          <div className={globalStats.fails === 0 ? 'kpi-pass' : 'kpi-warn'}>
            <dt>{words('Below 0.95×', '低于 0.95×', '0.95× 未満')[lang]}</dt>
            <dd>{globalStats.fails}</dd>
          </div>
        </dl>
      </section>

      {/* Primary View Switcher & Search */}
      <div className="bench-toolbar">
        <div className="choices" role="group" aria-label={words('Browse mode', '浏览视角', '表示モード')[lang]}>
          <button
            type="button"
            aria-pressed={mode === 'capability' && !activeReceiptId}
            onClick={() => resetDrill('capability')}
          >
            {words('By capability', '按功能分组', '機能別')[lang]}
          </button>
          <button
            type="button"
            aria-pressed={mode === 'hardware' && !activeReceiptId}
            onClick={() => resetDrill('hardware')}
          >
            {words('By hardware', '按硬件浏览', '機器別')[lang]}
          </button>
          <button
            type="button"
            aria-pressed={mode === 'receipts' || Boolean(activeReceiptId)}
            onClick={() => resetDrill('receipts')}
          >
            {words('All receipts', '原始收据', '全レシート')[lang]} ({receipts.length})
          </button>
        </div>

        <label className="filter-input bench-search">
          <Search size={15} aria-hidden="true" />
          <input
            id="bench-search-input"
            name="bench-search"
            type="search"
            value={query}
            onChange={e => setQuery(e.target.value)}
            placeholder={words(
              'Search SDPA, RVQ, GEMV, RTX 4090, case ID…',
              '搜索 SDPA、RVQ、流式解码、4090 或算子名…',
              'SDPA・RVQ・GEMV・機器名・ケース ID を検索…',
            )[lang]}
          />
        </label>
      </div>

      {/* VIEW 1: Capability Overview Cards */}
      {!isDrilledIn && mode === 'capability' && (
        <div className="cap-grid">
          {CAPABILITIES.map(cap => {
            const Icon = CAP_ICON[cap.id];
            const items = flatCases.filter(c => c.capability === cap.id);
            const stats = computeStats(items.map(c => c.strongest));
            const devices = [...new Set(items.map(c => c.hwLabel))];
            return (
              <button
                key={cap.id}
                type="button"
                className="cap-card"
                onClick={() => {
                  setActiveCap(cap.id);
                  setHwFilter('all');
                  setPrecFilter('all');
                  setSortBy('default');
                }}
              >
                <div className="cap-card-top">
                  <span className="cap-icon"><Icon size={18} strokeWidth={1.65} /></span>
                  <span className="cap-index">{cap.index}</span>
                  <span className="cap-count">{items.length} {words('cases', '项', '件')[lang]}</span>
                </div>
                <h3>{cap.title[lang]}</h3>
                <p>{cap.tagline[lang]}</p>
                <div className="cap-tags">
                  {cap.tags[lang].map(tag => <span key={tag}>{tag}</span>)}
                </div>
                <SpeedupStrip min={stats.min} geo={stats.geo} max={stats.max} />
                <div className="cap-metrics">
                  <span>
                    <small>{words('Min', '最低', '最小')[lang]}</small>
                    <b className={stats.min < 0.95 ? 'under' : undefined}>{formatSpeedup(stats.min)}</b>
                  </span>
                  <span>
                    <small>{words('Geomean', '几何均值', '幾何平均')[lang]}</small>
                    <b className={`tone-${speedupTone(stats.geo)}`}>{formatSpeedup(stats.geo)}</b>
                  </span>
                  <span>
                    <small>{words('Peak', '最高', '最大')[lang]}</small>
                    <b>{formatSpeedup(stats.max)}</b>
                  </span>
                </div>
                <div className="cap-devices">
                  {devices.map(d => <span key={d}>{d}</span>)}
                </div>
              </button>
            );
          })}
        </div>
      )}

      {/* VIEW 2: Hardware Overview Cards */}
      {!isDrilledIn && mode === 'hardware' && (
        <div className="hw-grid">
          {allHardware.map(hw => {
            const stats = computeStats(hw.items.map(c => c.strongest));
            const caps = [...new Set(hw.items.map(c => c.capability))];
            return (
              <button
                key={hw.key}
                type="button"
                className="hw-card"
                onClick={() => {
                  setActiveHw(hw.key);
                  setHwFilter('all');
                  setPrecFilter('all');
                  setSortBy('default');
                }}
              >
                <div className="hw-card-top">
                  <span className={`hw-kind ${hw.kind}`}>{hw.kind.toUpperCase()}</span>
                  {hw.ceiling && (
                    <span className="hw-ceiling">
                      <Gauge size={13} /> {hw.ceiling >= 100 ? hw.ceiling.toFixed(0) : hw.ceiling.toFixed(1)} GB/s {words('ceiling', '带宽上限', '帯域上限')[lang]}
                    </span>
                  )}
                </div>
                <h3>{hw.label}</h3>
                <p className="chart-note">
                  {hw.items.length} {words('cases across', '项用例，覆盖', 'ケース・')[lang]} {hw.receipts.size} {words('receipts', '份收据', 'レシート')[lang]}
                </p>
                <SpeedupStrip min={stats.min} geo={stats.geo} max={stats.max} />
                <div className="cap-metrics">
                  <span><small>{words('Min', '最低', '最小')[lang]}</small><b>{formatSpeedup(stats.min)}</b></span>
                  <span><small>{words('Geomean', '几何均值', '幾何平均')[lang]}</small><b className={`tone-${speedupTone(stats.geo)}`}>{formatSpeedup(stats.geo)}</b></span>
                  <span><small>{words('Peak', '最高', '最大')[lang]}</small><b>{formatSpeedup(stats.max)}</b></span>
                </div>
                <div className="cap-tags">
                  {caps.map(cid => <span key={cid}>{CAPABILITY_MAP[cid].title[lang]}</span>)}
                </div>
              </button>
            );
          })}
        </div>
      )}

      {/* VIEW 3: All Receipts Directory */}
      {!isDrilledIn && mode === 'receipts' && (
        <div className="receipts-directory">
          <div className="receipt-filter-panel">
            <div className="receipt-filter-row">
              <span className="receipt-filter-label">{words('Suite', '套件', 'スイート')[lang]}</span>
              <div className="choices" role="group" aria-label={words('Filter by suite', '按套件筛选', 'スイートで絞り込み')[lang]}>
                {([
                  ['all', words('All', '全部', 'すべて')],
                  ['phase-a', words('A0–A6 Mixed Precision', 'A0–A6 混合精度', 'A0–A6 混合精度')],
                  ['b1', words('B1 Complex64', 'B1 复数', 'B1 Complex64')],
                  ['b2', words('B2 Indexing', 'B2 索引', 'B2 索引')],
                  ['b3', words('B3 Masks & RoPE', 'B3 掩码与 RoPE', 'B3 マスク・RoPE')],
                  ['foundation', words('Foundation FP32', 'Foundation FP32', 'Foundation FP32')],
                  ['pointwise', words('Pointwise v2', 'Pointwise v2', 'Pointwise v2')],
                ] as const).map(([key, label]) => (
                  <button key={key} type="button" aria-pressed={receiptSeries === key} onClick={() => setReceiptSeries(key)}>
                    {label[lang]}
                  </button>
                ))}
              </div>
            </div>

            <div className="receipt-filter-row">
              <span className="receipt-filter-label">{words('Hardware', '硬件', '機器')[lang]}</span>
              <div className="choices" role="group" aria-label={words('Filter by hardware', '按硬件筛选', '機器で絞り込み')[lang]}>
                <button type="button" aria-pressed={receiptHw === 'all'} onClick={() => setReceiptHw('all')}>
                  {words('All', '全部', 'すべて')[lang]}
                </button>
                <button type="button" aria-pressed={receiptHw === 'gpu'} onClick={() => setReceiptHw('gpu')}>
                  GPU
                </button>
                <button type="button" aria-pressed={receiptHw === 'cpu'} onClick={() => setReceiptHw('cpu')}>
                  CPU
                </button>
                {allHardware.map(hw => (
                  <button key={hw.key} type="button" aria-pressed={receiptHw === hw.key} onClick={() => setReceiptHw(hw.key)}>
                    {hw.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="receipt-filter-row">
              <span className="receipt-filter-label">{words('Sort', '排序', '並び替え')[lang]}</span>
              <div className="choices" role="group" aria-label={words('Receipt order', '收据排序', 'レシート並び順')[lang]}>
                {([
                  ['newest', words('Newest first', '按最新日期', '新しい順')],
                  ['id', words('By suite ID', '按套件编号', 'スイート ID 順')],
                  ['device', words('By hardware', '按硬件归类', '機器別')],
                  ['geomean-desc', words('Highest geomean', '均值从高到低', '幾何平均が高い順')],
                  ['min-asc', words('Lowest floor (audit)', '最低项审计', '最小値から監査')],
                  ['cases-desc', words('Most cases', '用例数从多到少', 'ケース数が多い順')],
                ] as const).map(([key, label]) => (
                  <button key={key} type="button" aria-pressed={receiptSort === key} onClick={() => setReceiptSort(key)}>
                    {label[lang]}
                  </button>
                ))}
              </div>
              <div className="receipt-filter-status">
                <span>
                  {words(
                    `Showing ${visibleReceipts.length} / ${receipts.length}`,
                    `显示 ${visibleReceipts.length} / ${receipts.length} 份`,
                    `${visibleReceipts.length} / ${receipts.length} 件`,
                  )[lang]}
                </span>
                {(receiptSeries !== 'all' || receiptHw !== 'all') && (
                  <button
                    type="button"
                    className="receipt-reset-btn"
                    onClick={() => {
                      setReceiptSeries('all');
                      setReceiptHw('all');
                    }}
                  >
                    {words('Reset', '重置', 'リセット')[lang]}
                  </button>
                )}
              </div>
            </div>
          </div>

          <div className="receipt-card-grid">
            {visibleReceipts.map(r => {
              const stats = receiptStatsMap.get(r.id)!;
              const hasHistory = Boolean(historyMap[r.id]?.length);
              return (
                <article key={r.id} className="receipt-card">
                  <div className="receipt-card-top">
                    <span className="suite-pill">{r.suite}</span>
                    <time>{r.measuredAt}</time>
                  </div>
                  <h3>{r.device}</h3>
                  <p className="chart-note">{r.scope}</p>
                  <div className="receipt-meta-row">
                    <span>{r.cases.length} {words('cases', '用例', '件')[lang]}</span>
                    <span className={`tone-${speedupTone(stats.geo)}`}>gm {formatSpeedup(stats.geo)}</span>
                    <span>{words('min', '最低', '最小')[lang]} {formatSpeedup(stats.min)}</span>
                    {r.parityPassed === true && <span className="parity-ok">parity ✓</span>}
                    {hasHistory && <span className="hist-badge">{words('2 runs', '含历史对比', '履歴あり')[lang]}</span>}
                  </div>
                  <small className="receipt-tech">
                    {r.commit} · {r.protocolId}
                    {r.torchVersion ? ` · PyTorch ${r.torchVersion}` : ''}
                    {r.cudaVersion ? ` · CUDA ${r.cudaVersion}` : ''}
                    {r.threads ? ` · ${r.threads}T` : ''}
                    {!r.sourceRetained ? ` · ${words('raw retired', '原始文件已归档清理', '元ファイル整理済')[lang]}` : ''}
                  </small>
                  <div className="receipt-card-actions">
                    <button
                      type="button"
                      className="quiet-button"
                      onClick={() => {
                        setActiveReceiptId(r.id);
                        setHwFilter('all');
                        setPrecFilter('all');
                      }}
                    >
                      {words('Inspect cases', '查看明细', 'ケースを見る')[lang]}
                    </button>
                    <a
                      className="text-link"
                      download={`benchmark-${r.id}.csv`}
                      href={`data:text/csv;charset=utf-8,${encodeURIComponent(receiptToCsv(r))}`}
                    >
                      <Download size={14} /> CSV
                    </a>
                  </div>
                </article>
              );
            })}
          </div>
          {visibleReceipts.length === 0 && (
            <p className="empty">
              {words('No receipts match the current filter.', '当前筛选条件下没有匹配的收据。', '現在の条件に一致するレシートがありません。')[lang]}
            </p>
          )}
        </div>
      )}

      {/* DRILL-IN DETAIL VIEW (Capability, Hardware, Receipt, or Search) */}
      {isDrilledIn && (
        <section className="drill-view">
          <div className="drill-head">
            <button type="button" className="quiet-button" onClick={() => resetDrill()}>
              <ArrowLeft size={15} />
              {words('Back to overview', '返回总览', '一覧に戻る')[lang]}
            </button>
            <div className="drill-title">
              <h2>
                {normalizedQuery
                  ? `${words('Search results for', '搜索结果：', '検索結果: ')[lang]} “${query.trim()}”`
                  : activeReceipt
                    ? `${activeReceipt.suite} · ${getHardwareGroup(activeReceipt.device).label}`
                    : activeCapMeta
                      ? activeCapMeta.title[lang]
                      : activeHwMeta?.label}
              </h2>
              {activeCapMeta && !normalizedQuery && <p>{activeCapMeta.explain[lang]}</p>}
              {activeCapMeta && !normalizedQuery && (
                <p className="metric-hint">
                  <Gauge size={14} aria-hidden="true" /> {activeCapMeta.metricHint[lang]}
                </p>
              )}
              {activeReceipt && !normalizedQuery && (
                <p className="chart-note">
                  {activeReceipt.device} · {activeReceipt.measuredAt} · {activeReceipt.commit} · {activeReceipt.protocolId} · sha256:{activeReceipt.sourceSha256.slice(0, 10)}
                  {!activeReceipt.sourceRetained && ` · ${words('raw source retired', '原始测量文件已清理', '元ファイル整理済')[lang]}`}
                </p>
              )}
            </div>
            <div className="drill-stat-pill">
              <div>
                <small>{words('Geomean', '几何均值', '幾何平均')[lang]}</small>
                <b className={`tone-${speedupTone(drillStats.geo)}`}>{formatSpeedup(drillStats.geo)}</b>
              </div>
              <div>
                <small>{words('Min', '最低', '最小')[lang]}</small>
                <b className={drillStats.min < 0.95 ? 'under' : undefined}>{formatSpeedup(drillStats.min)}</b>
              </div>
              <div>
                <small>{words('Cases', '用例', '件数')[lang]}</small>
                <b>{drillItems.length}</b>
              </div>
            </div>
          </div>

          {activeReceipt && !normalizedQuery && (
            <div className="drill-receipt-actions">
              <a
                className="text-link"
                download={`benchmark-${activeReceipt.id}.csv`}
                href={`data:text/csv;charset=utf-8,${encodeURIComponent(receiptToCsv(activeReceipt))}`}
              >
                <Download size={15} /> {words('Download full CSV (with diagnostics)', '下载完整 CSV（含诊断指标）', '診断付き CSV をダウンロード')[lang]}
              </a>
            </div>
          )}

          {/* Heatmap for 56-case Pointwise v2 */}
          {showHeatmap && (
            <PointwiseHeatmap
              receipts={activeReceiptId ? pointwiseReceipts.filter(r => r.id === activeReceiptId) : pointwiseReceipts}
              lang={lang}
            />
          )}

          {/* Case List Controls & Rows */}
          {visibleRowsBase.length > 0 && (
            <>
              <div className="case-controls">
                {availHwFilters.length > 1 && (
                  <div className="choices" role="group" aria-label={words('Filter by hardware', '按硬件筛选', '機器で絞り込み')[lang]}>
                    <button type="button" aria-pressed={hwFilter === 'all'} onClick={() => setHwFilter('all')}>
                      {words('All devices', '全部硬件', '全機器')[lang]}
                    </button>
                    {availHwFilters.map(([key, label]) => (
                      <button key={key} type="button" aria-pressed={hwFilter === key} onClick={() => setHwFilter(key)}>
                        {label}
                      </button>
                    ))}
                  </div>
                )}

                {availPrecFilters.length > 1 && (
                  <div className="choices" role="group" aria-label={words('Filter by precision', '按精度筛选', '精度で絞り込み')[lang]}>
                    <button type="button" aria-pressed={precFilter === 'all'} onClick={() => setPrecFilter('all')}>
                      {words('All dtypes', '全部精度', '全精度')[lang]}
                    </button>
                    {availPrecFilters.map(p => (
                      <button key={p} type="button" aria-pressed={precFilter === p} onClick={() => setPrecFilter(p)}>
                        {p}
                      </button>
                    ))}
                  </div>
                )}

                <div className="case-controls-right">
                  <label className="arch-select">
                    <span className="sr-only">{words('Sort order', '排序方式', '並び順')[lang]}</span>
                    <span>
                      <select id="bench-sort-select" name="bench-sort" value={sortBy} onChange={e => setSortBy(e.target.value as SortMode)}>
                        <option value="default">{words('Default order', '默认顺序', '既定順')[lang]}</option>
                        <option value="speedup-desc">{words('Highest speedup', '加速比从高到低', '速度比の高い順')[lang]}</option>
                        <option value="speedup-asc">{words('Lowest speedup (audit)', '加速比从低到高', '速度比の低い順')[lang]}</option>
                        <option value="latency-asc">{words('Lowest latency', '耗时从短到长', '時間の短い順')[lang]}</option>
                      </select>
                      <ChevronDown size={14} />
                    </span>
                  </label>
                  <button
                    type="button"
                    className="quiet-button diag-toggle"
                    aria-pressed={showDiag}
                    onClick={() => setShowDiag(v => !v)}
                  >
                    <Cpu size={14} />
                    {words('Diagnostics', '带宽/尾延迟/显存', '帯域・P99・メモリ')[lang]}
                  </button>
                </div>
              </div>

              {showHeatmap && (
                <h3 className="sub-section-head">
                  {words('Explicit precision casts (FP32 ↔ BF16 ↔ FP16)', '显式精度转换（FP32 ↔ BF16 ↔ FP16）', '明示的な精度変換（FP32 ↔ BF16 ↔ FP16）')[lang]}
                </h3>
              )}

              <div className="case-list">
                {filteredRows.map(item => {
                  const desc = describeCase(item.row.name, item.row.kind, lang);
                  const isOpen = expandedKey === item.key;
                  const diag = item.row.diagnostics;
                  const hasDiag = Boolean(
                    diag && (diag.gbps !== undefined || diag.tflops !== undefined || diag.p95Us !== undefined || diag.p99Us !== undefined || diag.workspaceBytes !== undefined || diag.trackedBytes !== undefined),
                  );
                  const deltaPct = item.prevSpeedup ? ((item.strongest.speedup - item.prevSpeedup) / item.prevSpeedup) * 100 : null;
                  const maxUs = Math.max(item.row.fastAudioUs, ...item.row.comparisons.map(c => c.otherUs));

                  return (
                    <article key={item.key} className={`case-row${isOpen ? ' is-open' : ''}`}>
                      <button
                        type="button"
                        className="case-row-main"
                        aria-expanded={isOpen}
                        onClick={() => setExpandedKey(isOpen ? null : item.key)}
                      >
                        <div className="case-info">
                          <div className="case-title-line">
                            <strong>{desc.title}</strong>
                            <span className="phase-pill">{desc.phase[lang]}</span>
                            <span className="hw-pill">
                              {item.hwLabel}
                              {item.receipt.threads && item.receipt.id.startsWith('a5-xeon-') ? ` · ${item.receipt.threads}T` : ''}
                            </span>
                          </div>
                          <div className="case-sub-line">
                            <code>{item.row.name}</code>
                            {desc.params.map(p => <span key={p} className="param-pill">{p}</span>)}
                          </div>
                        </div>

                        <div className="case-chart-col">
                          <SpeedupBar speedup={item.strongest.speedup} scaleMax={scaleMax} />
                          <span className="case-comp-label">{item.strongest.mode}</span>
                        </div>

                        <div className="case-score-col">
                          <b className={`tone-${speedupTone(item.strongest.speedup)}`}>
                            {formatSpeedup(item.strongest.speedup)}
                          </b>
                          <small>
                            {formatUs(item.row.fastAudioUs)} / {formatUs(item.strongest.otherUs)}
                          </small>
                          {deltaPct !== null && Math.abs(deltaPct) >= 0.5 && (
                            <em className={`delta-chip${deltaPct > 0 ? ' up' : ' down'}`}>
                              vs {item.prevDate?.slice(5)}: {deltaPct > 0 ? '+' : ''}{deltaPct.toFixed(0)}%
                            </em>
                          )}
                        </div>
                        <ChevronDown size={16} className="case-chevron" aria-hidden="true" />
                      </button>

                      {/* Optional inline diagnostics strip */}
                      {(showDiag || isOpen) && hasDiag && diag && (
                        <div className="diag-strip">
                          {diag.gbps !== undefined && (
                            <BandwidthBar
                              gbps={diag.gbps}
                              ceilingGbps={item.receipt.ceilingGbps ?? deviceCeilingByKey.get(item.hwKey)}
                              lang={lang}
                            />
                          )}
                          {diag.tflops !== undefined && (
                            <span className="diag-chip">
                              <span className="diag-label">{words('Compute', '算力', '演算性能')[lang]}</span>
                              <b>{diag.tflops >= 10 ? diag.tflops.toFixed(1) : diag.tflops.toFixed(2)} TFLOPS</b>
                            </span>
                          )}
                          {(diag.p95Us !== undefined || diag.p99Us !== undefined) && (
                            <span className="diag-chip">
                              <span className="diag-label">{words('Tail latency', '尾延迟', '末尾遅延')[lang]}</span>
                              <b>
                                {diag.p95Us !== undefined ? `P95 ${formatUs(diag.p95Us)}` : ''}
                                {diag.p95Us !== undefined && diag.p99Us !== undefined ? ' · ' : ''}
                                {diag.p99Us !== undefined ? `P99 ${formatUs(diag.p99Us)}` : ''}
                              </b>
                            </span>
                          )}
                          {diag.workspaceBytes !== undefined && (
                            <span className="diag-chip">
                              <span className="diag-label">{words('Workspace', '临时工作区', '作業領域')[lang]}</span>
                              <b>{formatBytes(diag.workspaceBytes)}</b>
                            </span>
                          )}
                          {diag.trackedBytes !== undefined && (
                            <span className="diag-chip">
                              <span className="diag-label">{words('Tracked memory', '追踪显存', '追跡メモリ')[lang]}</span>
                              <b>{formatBytes(diag.trackedBytes)}</b>
                            </span>
                          )}
                        </div>
                      )}

                      {/* Expanded All-Modes Comparison Panel */}
                      {isOpen && (
                        <div className="case-detail">
                          {desc.note && <p className="case-explain">{desc.note}</p>}
                          <div className="comp-bars">
                            <div className="comp-bar-row is-native">
                              <span className="comp-bar-label">fast-audio</span>
                              <span className="comp-bar-track">
                                <i className="native-bar" style={{ width: `${(item.row.fastAudioUs / maxUs) * 100}%` }} />
                              </span>
                              <span className="comp-bar-val">{formatUs(item.row.fastAudioUs)}</span>
                              <span className="comp-bar-sp">{words('baseline', '实测耗时', '実測')[lang]}</span>
                            </div>
                            {[...item.row.comparisons]
                              .sort((a, b) => a.otherUs - b.otherUs)
                              .map((comp, idx) => (
                                <div key={comp.mode + idx} className={`comp-bar-row${idx === 0 ? ' is-strongest' : ''}`}>
                                  <span className="comp-bar-label">
                                    {comp.mode}
                                    {idx === 0 && <em>{words('strongest', '最强', '最強')[lang]}</em>}
                                  </span>
                                  <span className="comp-bar-track">
                                    <i className="torch-bar" style={{ width: `${(comp.otherUs / maxUs) * 100}%` }} />
                                  </span>
                                  <span className="comp-bar-val">{formatUs(comp.otherUs)}</span>
                                  <span className="comp-bar-sp">
                                    <b className={`tone-${speedupTone(comp.speedup)}`}>{formatSpeedup(comp.speedup)}</b>
                                  </span>
                                </div>
                              ))}
                          </div>
                          <div className="case-receipt-foot">
                            <span>
                              {item.receipt.suite} · {item.receipt.device} · {item.receipt.measuredAt} · {item.receipt.commit} · {item.receipt.protocolId}
                              {item.prevSpeedup !== undefined && item.prevDate && ` · ${words('Prior', '上次', '前回')[lang]} (${item.prevDate}): ${formatSpeedup(item.prevSpeedup)}`}
                            </span>
                            <a
                              className="text-link"
                              download={`benchmark-${item.receipt.id}.csv`}
                              href={`data:text/csv;charset=utf-8,${encodeURIComponent(receiptToCsv(item.receipt))}`}
                            >
                              <Download size={13} /> CSV
                            </a>
                          </div>
                        </div>
                      )}
                    </article>
                  );
                })}
                {filteredRows.length === 0 && (
                  <p className="empty">
                    {words('No workloads match your current filter.', '当前筛选下没有匹配的用例。', '条件に一致するケースがありません。')[lang]}
                  </p>
                )}
              </div>
            </>
          )}

          {normalizedQuery && drillItems.length === 0 && (
            <p className="empty">
              {words('No workloads matched your search.', '未找到匹配的算子或场景，试试搜索 SDPA、Conv1d、RVQ 或 RTX 4090。', '一致するケースが見つかりません。')[lang]}
            </p>
          )}
        </section>
      )}

      {/* Archived Superseded Runs & Non-Publishable Reference Baseline */}
      {archived.length > 0 && (
        <details className="archive-section">
          <summary>
            <Archive size={16} />
            <span>
              {words(
                `Archive & unoptimized reference records (${archived.length})`,
                `历史归档与参考基线（${archived.length} 份，不计入正式成绩）`,
                `過去の記録・参照ベースライン（${archived.length} 件・公開集計外）`,
              )[lang]}
            </span>
            <ChevronDown size={15} className="archive-caret" />
          </summary>
          <p className="chart-note">
            {words(
              'Includes superseded L4 / RTX 3090 receipts replaced by newer runs, plus the unoptimized portable Cpu::Reference baseline kept purely for audit honesty.',
              '包含已被新测试取代的 L4 / RTX 3090 历史记录，以及未优化的纯便携 Cpu::Reference 对照基线（仅作审计留档，不混入发布指标）。',
              '新しい測定に置き換わった L4 / RTX 3090 の記録と、監査用に残している未最適化の Cpu::Reference 参照結果です。',
            )[lang]}
          </p>
          <div className="archive-list">
            {archived.map(r => {
              const isExp = expandedArchiveId === r.id;
              return (
                <div key={r.id} className="archive-item">
                  <button
                    type="button"
                    className="archive-row"
                    aria-expanded={isExp}
                    onClick={() => setExpandedArchiveId(isExp ? null : r.id)}
                  >
                    <span className="archive-id">{r.id}</span>
                    <span className={`archive-badge ${r.publishable ? 'superseded' : 'reference'}`}>
                      {r.publishable ? 'superseded' : 'reference (pub=0)'}
                    </span>
                    <span className="archive-dev">{r.device}</span>
                    <time>{r.measuredAt}</time>
                    <span>{r.cases.length} {words('cases', '项', '件')[lang]}</span>
                    <ChevronDown size={14} />
                  </button>
                  {isExp && (
                    <div className="table-scroll archive-table-wrap">
                      <table className="bench-table">
                        <thead>
                          <tr>
                            <th>{words('Case', '用例', 'ケース')[lang]}</th>
                            <th>fast-audio</th>
                            <th>{words('Strongest PyTorch', '最强 PyTorch 对比', '最強 PyTorch 比較')[lang]}</th>
                            <th>{words('Speedup', '速度比', '速度比')[lang]}</th>
                          </tr>
                        </thead>
                        <tbody>
                          {r.cases.map(c => {
                            const best = getStrongestComparison(c.comparisons);
                            return (
                              <tr key={c.name}>
                                <th>{c.name}</th>
                                <td>{formatUs(c.fastAudioUs)}</td>
                                <td>{best.mode} · {formatUs(best.otherUs)}</td>
                                <td>
                                  <b className={best.speedup < 0.95 ? 'under' : undefined}>
                                    {formatSpeedup(best.speedup)}
                                  </b>
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </details>
      )}
    </div>
  );
}
