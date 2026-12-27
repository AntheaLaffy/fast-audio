import { useRef, useState, type KeyboardEvent } from 'react';
import { BookOpen, ChevronDown, ChevronsDown, Cpu, FileCode2, Layers3, ListTree, Search, SlidersHorizontal, X } from 'lucide-react';
import sky from '../assets/atlas/observatory-1600.webp';
import smallSky from '../assets/atlas/observatory-720.webp';
import { moduleFilters, moduleIds, searchApi, symbolCount, type ModuleFilter } from '../data/apiSearch';
import { CODE_EXAMPLES } from '../data/codeExamples';
import { ui, words, type Lang } from '../data/i18n';
import { ApiResult } from './ApiResults';
import { CodeBlock } from './CodeBlock';

const views = {
  index: { label: words('Symbol index', '符号索引', 'シンボル索引'), icon: ListTree },
  examples: { label: words('Code examples', '代码示例', 'コード例'), icon: FileCode2 },
};
type View = keyof typeof views;
const moduleLabel = words('Module', '模块', 'モジュール');
const pageSize = 12;

function SymbolIndex({ lang }: { lang: Lang }) {
  const [query, setQuery] = useState('');
  const [group, setGroup] = useState<ModuleFilter>('all');
  const [limit, setLimit] = useState(pageSize);
  const input = useRef<HTMLInputElement>(null);
  const results = searchApi(query, group);
  const count = results.length;
  const searchLabel = words('Search types, methods, or paths', '查找类型、方法或路径', '型・メソッド・パスを検索')[lang];
  const clearLabel = words('Clear search', '清空搜索', '検索をクリア')[lang];

  function changeQuery(value: string) {
    setQuery(value);
    setLimit(pageSize);
  }

  return <>
    <div className="api-search-line">
      <div className="api-search-box"><Search size={20}/>
        <input ref={input} type="search" aria-label={searchLabel} placeholder={searchLabel} value={query} onChange={e => changeQuery(e.target.value)}/>
        {query && <button aria-label={clearLabel} title={clearLabel} onClick={() => { changeQuery(''); input.current?.focus(); }}><X size={16}/></button>}
      </div>
      <span className="api-count" role="status">{words(count + (count === 1 ? ' result' : ' results'), count + ' 项结果', count + ' 件')[lang]}</span>
    </div>
    <div className="module-filters" role="group" aria-label={moduleLabel[lang]}>
      <span><SlidersHorizontal size={14}/>{moduleLabel[lang]}</span>
      {moduleIds.map(id => <button key={id} aria-pressed={id === group}
        onClick={() => { setGroup(id); setLimit(pageSize); }}>{moduleFilters[id][lang]}</button>)}
    </div>
    {count > 0 ? <div className="symbol-catalog">
      <div className="catalog-columns" aria-hidden="true"><span>{words('Symbol', '符号', 'シンボル')[lang]}</span><span>{moduleLabel[lang]}</span><span>{words('Kind', '种类', '種類')[lang]}</span></div>
      <ul className="catalog-list">{results.slice(0, limit).map(hit =>
        <ApiResult key={hit.symbol.path + (hit.method ? '::' + hit.method.name : '')} hit={hit} lang={lang}/>)}</ul>
      {limit < count && <div className="more-results"><button onClick={() => setLimit(limit + pageSize)}>
        <ChevronsDown size={16}/>{words('Show more', '显示更多', 'さらに表示')[lang]}<span>{limit} / {count}</span>
      </button></div>}
    </div> : <div className="no-api-results"><Search size={23}/><p>{ui.noResults[lang]}</p>
      <button className="text-link" onClick={() => { changeQuery(''); setGroup('all'); input.current?.focus(); }}>
        {words('Reset filters', '重置筛选', '絞り込みをリセット')[lang]}</button></div>}
  </>;
}

function Examples({ lang }: { lang: Lang }) {
  const [selected, setSelected] = useState(CODE_EXAMPLES[0]);
  return <div className="api-examples">
    <div className="example-picker" role="group" aria-label={views.examples.label[lang]}>
      {CODE_EXAMPLES.map(example => <button key={example.id} aria-pressed={selected.id === example.id}
        onClick={() => setSelected(example)}>{example.title[lang]}</button>)}</div>
    <section className="example-sheet"><h2>{selected.title[lang]}</h2><p>{selected.description[lang]}</p>
      <CodeBlock code={selected.code} filename={selected.filename} lang={lang}/>
    </section>
  </div>;
}

export function CodeShowcase({ lang }: { lang: Lang }) {
  const [view, setView] = useState<View>('index');
  const isIndex = view === 'index';
  const exampleCount = CODE_EXAMPLES.length;

  function handleTabKey(event: KeyboardEvent<HTMLDivElement>) {
    let next: View;
    switch (event.key) {
      case 'ArrowRight':
      case 'ArrowLeft': next = view === 'index' ? 'examples' : 'index'; break;
      case 'Home': next = 'index'; break;
      case 'End': next = 'examples'; break;
      default: return;
    }
    event.preventDefault();
    setView(next);
    document.getElementById('api-tab-' + next)?.focus();
  }

  return <div className="api-reference">
    <header className="api-cover">
      <div className="api-masthead">
        <img src={sky} srcSet={smallSky + ' 720w, ' + sky + ' 1600w'} sizes="(max-width: 650px) 60vw, 760px" alt="" width="1600" height="900"/>
        <div className="api-title"><h1>Rust <em>API</em></h1>
          <p><span><Cpu size={15}/>{isIndex ? words('Default CPU build', '默认 CPU 构建', '標準 CPU ビルド')[lang] : 'CPU / CUDA'}</span>
            <i aria-hidden="true"/><span><Layers3 size={15}/>{isIndex ? words(symbolCount + ' symbols', symbolCount + ' 个符号', symbolCount + ' シンボル')[lang]
              : words(exampleCount + ' examples', exampleCount + ' 个示例', exampleCount + ' 件のコード例')[lang]}</span></p>
        </div>
      </div>
      <div role="tablist" aria-label={words('API reference views', 'API 参考视图', 'API リファレンスの表示')[lang]} className="api-tabs" onKeyDown={handleTabKey}>
        {(Object.keys(views) as View[]).map(id => {
          const { label, icon: Icon } = views[id];
          return <button key={id} id={'api-tab-' + id} type="button" role="tab" aria-selected={view === id}
            aria-controls={'api-panel-' + id} tabIndex={view === id ? 0 : -1} onClick={() => setView(id)}><Icon size={17}/>{label[lang]}</button>;
        })}
      </div>
    </header>
    <div role="tabpanel" id="api-panel-index" aria-labelledby="api-tab-index" hidden={view !== 'index'}><SymbolIndex lang={lang}/></div>
    <div role="tabpanel" id="api-panel-examples" aria-labelledby="api-tab-examples" hidden={view !== 'examples'}><Examples lang={lang}/></div>
    <details className="rustdoc-note"><summary><BookOpen size={16}/>{words('Build Rustdoc for your Cargo features', '生成当前 Cargo 功能的 Rustdoc', '有効な Cargo 機能の Rustdoc を生成')[lang]}<ChevronDown size={15}/></summary>
      <CodeBlock lang={lang} shell code="cargo doc --locked --no-deps --open"/>
    </details>
  </div>;
}
