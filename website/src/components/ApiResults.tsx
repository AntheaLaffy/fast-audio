import { useState } from 'react';
import { Box, Braces, ChevronDown, Code2, FileCode2, GitFork, Hash, Layers3, ListTree, Parentheses } from 'lucide-react';
import type { ApiHit } from '../data/apiSearch';
import { CODE_EXAMPLES, type CodeExample } from '../data/codeExamples';
import { words, type Lang, type Words } from '../data/i18n';
import { CodeBlock } from './CodeBlock';
import { highlightRustLine } from './SyntaxHighlight';

const kinds: Record<string, { icon: typeof Box; label: Words }> = {
  struct: { icon: Box, label: words('Struct', '结构体', '構造体') },
  enum: { icon: GitFork, label: words('Enum', '枚举', '列挙型') },
  fn: { icon: Parentheses, label: words('Function', '函数', '関数') },
  method: { icon: Parentheses, label: words('Method', '方法', 'メソッド') },
  trait: { icon: Braces, label: words('Trait', '特征', 'トレイト') },
  constant: { icon: Hash, label: words('Constant', '常量', '定数') },
  type: { icon: Layers3, label: words('Type alias', '类型别名', '型エイリアス') },
};

function Signature({ value }: { value: string }) {
  return <pre className="api-signature" tabIndex={0}><code>{highlightRustLine(value)}</code></pre>;
}

function RelatedExample({ example, lang }: { example: CodeExample; lang: Lang }) {
  const [open, setOpen] = useState(false);
  const label = words('View example · ' + example.title.en, '查看' + example.title.zh + '示例', example.title.ja + 'の例を見る')[lang];
  return <details className="related-example" onToggle={e => setOpen(e.currentTarget.open)}>
    <summary><FileCode2 size={15}/>{label}<ChevronDown size={14}/></summary>
    {open && <CodeBlock code={example.code} filename={example.filename} lang={lang}/>}
  </details>;
}

export function ApiResult({ hit, lang }: { hit: ApiHit; lang: Lang }) {
  const { symbol, method } = hit;
  const [open, setOpen] = useState(false);
  const kind = method ? 'method' : symbol.kind;
  const { icon: Icon, label } = kinds[kind] ?? { icon: Code2, label: words(kind, kind, kind) };
  const path = method ? symbol.path + '::' + method.name : symbol.path;
  const example = CODE_EXAMPLES.find(item => item.symbols.includes(path));
  const head = <>
    <span className="symbol-name"><span className={'symbol-icon kind-' + kind}><Icon size={17}/></span>
      <code>{method ? <><span>{symbol.path}::</span>{method.name}</> :
        <>{symbol.module && <span>{symbol.module}::</span>}{symbol.name}</>}</code>
    </span>
    <code className="symbol-module">{symbol.module ? 'fast_audio::' + symbol.module : 'fast_audio'}</code>
    <span className={'symbol-kind kind-' + kind}>{label[lang]}</span>
  </>;
  if (method) return <li className="method-result">
    <div className="symbol-row">{head}</div>
    <div className="method-preview"><Signature value={method.signature}/>{example && <RelatedExample example={example} lang={lang}/>}</div>
  </li>;
  return <li><details className="symbol-result" onToggle={e => setOpen(e.currentTarget.open)}>
    <summary className="symbol-row">{head}<ChevronDown className="row-toggle" size={16}/></summary>
    {open && <div className="symbol-detail">
      <h3>{words('Declaration', '声明', '宣言')[lang]}</h3><Signature value={symbol.decl}/>
      {example && <RelatedExample example={example} lang={lang}/>}
      {symbol.methods.length > 0 && <section className="symbol-methods">
        <h3><ListTree size={15}/>{words('Methods', '方法', 'メソッド')[lang]} <span>{symbol.methods.length}</span></h3>
        {symbol.methods.map(item => <Signature key={item.signature} value={item.signature}/>)}
      </section>}
    </div>}
  </details></li>;
}
