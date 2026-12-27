import { useState } from 'react';
import { Search } from 'lucide-react';
import { operators, statusNames, type Status } from '../data/coverage';
import { ui, words, type Lang } from '../data/i18n';

export function CoverageMatrix({ lang }: { lang: Lang }) {
  const [filter, setFilter] = useState<Status|'all'>('all');
  const [query, setQuery] = useState('');
  const label = words('Find an operator or backend', '搜索算子或后端', '演算またはバックエンドを検索')[lang];
  const matched = operators.filter(row => (filter === 'all' || row.status === filter) && [row.name,row.precision,row.cpu,row.gpu,...Object.values(row.notes)].join(' ').toLowerCase().includes(query.trim().toLowerCase()));
  return <div className="reading"><p>{words('The table tracks the FP32 foundation plus explicit BF16, FP16 and TF32 mixed precision and Complex64 paths. A verified gradient has an explicit local derivative on CPU and CUDA. A standalone primitive runs on its own and is not yet wired into the tape.', '下表记录 FP32 基础算子，以及显式 BF16、FP16、TF32 混合精度与 Complex64 路径。已验证梯度表示 CPU 和 CUDA 均有经过验证的显式局部导数；独立原语已可单独调用，尚未接入 Tape。', '表には FP32 基盤に加え、明示的な BF16・FP16・TF32 混合精度と Complex64 の対応状況を示します。勾配検証済みの演算には、CPU と CUDA 双方の明示的な局所微分があります。単体プリミティブは単独で動作しますが、Tape にはまだ接続していません。')[lang]}</p>
    <div className="choices">{(['all','verified','primitive','inference','planned'] as const).map(key => <button aria-pressed={filter === key} key={key} onClick={() => setFilter(key)}>{(key === 'all' ? ui.all : statusNames[key])[lang]}</button>)}</div>
    <label className="filter-input"><Search size={18}/><input type="search" value={query} onChange={e => setQuery(e.target.value)} placeholder={label} aria-label={label}/></label>
    <div className="operator-list">{matched.map(row => <article key={row.name}><div><h2>{row.title ? row.title[lang] : row.name}</h2><span className={'status status-' + row.status}>{statusNames[row.status][lang]}</span></div><p>{row.notes[lang]}</p><small>{words('Precision','精度','精度')[lang]} <b>{row.precision}</b><span>CPU <b>{row.cpu}</b></span><span>GPU <b>{row.gpu}</b></span></small></article>)}
    {!matched.length && <p className="empty">{ui.noResults[lang]}</p>}</div>
  </div>;
}
