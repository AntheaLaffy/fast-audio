import { useState } from 'react';
import receiptsData from '../data/benchmarkReceipts.json';
import { words, type Lang } from '../data/i18n';

type Receipt = (typeof receiptsData.receipts)[number];

const receipts = receiptsData.receipts as Receipt[];
const suites = [...new Set(receipts.map(receipt => receipt.suite))];

export function ReceiptBenchmarks({ lang }: { lang: Lang }) {
  const [suite, setSuite] = useState(suites[0]);
  const available = receipts.filter(receipt => receipt.suite === suite);
  const [selectedId, setSelectedId] = useState(available[0].id);
  const receipt = available.find(row => row.id === selectedId) ?? available[0];
  const csv = [
    'case,kind,fast_audio_us,comparator_mode,comparator_us,comparator_over_fast_audio,measured_at,commit,protocol_id,device,source,source_sha256,source_retained',
    ...receipt.cases.flatMap(row => row.comparisons.map(comparison => [
      row.name, row.kind, row.fastAudioUs, comparison.mode, comparison.otherUs,
      comparison.speedup.toFixed(4), receipt.measuredAt, receipt.commit, receipt.protocolId,
      receipt.device, receipt.source, receipt.sourceSha256, receipt.sourceRetained,
    ].map(value => `"${String(value).replaceAll('"', '""')}"`).join(','))),
  ].join('\n') + '\n';

  function chooseSuite(next: string) {
    setSuite(next);
    setSelectedId(receipts.find(row => row.suite === next)!.id);
  }

  return <div className="reading benchmark">
    <p>{words(
      'Each record is the latest matching receipt for one measurement suite and hardware stratum. Dates, protocol fields and PyTorch modes come from that receipt.',
      '每条记录对应一个测量套件和硬件平台下最新匹配的收据。日期、测量协议和 PyTorch 模式均取自该收据。',
      '各記録は測定スイートとハードウェア層ごとに一致した最新のレシートです。日付、測定条件、PyTorch モードはレシートから取得しています。',
    )[lang]}</p>
    <div className="choices" aria-label={words('Measurement suite', '测量套件', '測定スイート')[lang]}>
      {suites.map(name => <button key={name} aria-pressed={name === suite} onClick={() => chooseSuite(name)}>{name}</button>)}
    </div>
    {available.length > 1 && <div className="choices" aria-label={words('Hardware record', '硬件记录', 'ハードウェア記録')[lang]}>
      {available.map(row => <button key={row.id} aria-pressed={row.id === receipt.id} onClick={() => setSelectedId(row.id)}>{row.device}</button>)}
    </div>}
    <section className="bench-snapshot">
      <div>
        <span className="eyebrow">{receipt.suite} · {words('measured', '测量日期', '測定日')[lang]} {receipt.measuredAt}</span>
        <h2>{receipt.device}</h2>
        <p>{receipt.scope}</p>
        <p className="chart-note">{receipt.comparisonLabel}{receipt.torchVersion && ` ${receipt.torchVersion}`}
          {receipt.cudaVersion && ` · CUDA ${receipt.cudaVersion}`}
          {receipt.blocks !== null && receipt.blocks !== undefined && ` · ${receipt.blocks} ${words('blocks', '组', 'ブロック')[lang]}`}
          {receipt.warmup !== null && receipt.warmup !== undefined && ` · ${words('warmup', '预热', 'ウォームアップ')[lang]} ${receipt.warmup}`}
          {receipt.iters !== null && receipt.iters !== undefined && ` · ${words('iterations', '迭代', '反復')[lang]} ${receipt.iters}`}
        </p>
      </div>
      <div className="bench-stat"><strong>{receipt.cases.length}</strong><span>{words('reported cases, including calibration rows', '个已报告用例，包含校准项', '校正項目を含む報告ケース数')[lang]}</span></div>
    </section>
    <p className="chart-note">
      {words('Date basis', '日期依据', '日付の根拠')[lang]} · {receipt.dateBasis} · {receipt.commit} · {receipt.protocolId} · {receipt.source}
      {receipt.sourceRetained === false && ` · ${words('raw source retired', '原始测量文件已清理', '元の測定ファイルは整理済み')[lang]}`}
    </p>
    <div className="table-scroll"><table className="bench-table receipt-table"><thead><tr>
      <th>{words('Case', '用例', 'ケース')[lang]}</th>
      <th>{words('Type', '类型', '種類')[lang]}</th>
      <th>fast-audio (µs)</th>
      <th>{words('Comparator · latency and speedup', '对比项 · 耗时与速度比', '比較対象 · 時間と速度比')[lang]}</th>
    </tr></thead><tbody>{receipt.cases.map(row => <tr key={row.name}>
      <th>{row.name}</th><td>{row.kind}</td><td>{row.fastAudioUs.toFixed(2)}</td>
      <td><div className="receipt-comparisons">{row.comparisons.map((comparison, index) => <span key={comparison.mode + index}>
        <small>{comparison.mode}</small><b className={comparison.speedup < 0.95 ? 'under' : undefined}>{comparison.otherUs.toFixed(2)} µs · {comparison.speedup.toFixed(2)}×</b>
      </span>)}</div></td>
    </tr>)}</tbody></table></div>
    <p className="chart-note">{words('Speedup is PyTorch latency divided by fast-audio latency. Values below the 0.95× per-case floor are marked in red. No cases are hidden by averages.', '速度比为 PyTorch 耗时除以 fast-audio 耗时。低于 0.95× 单项门槛的数值标为红色，不用平均值隐藏任何用例。', '速度比は PyTorch の時間を fast-audio の時間で割った値です。ケース別基準の 0.95 倍を下回る値は赤字で表示し、平均値でケースを隠しません。')[lang]}</p>
    <a className="text-link" download={'benchmark-' + receipt.id + '.csv'} href={'data:text/csv;charset=utf-8,' + encodeURIComponent(csv)}>{words('Download this receipt', '下载这份测量记录', 'この測定記録をダウンロード')[lang]}</a>
  </div>;
}
