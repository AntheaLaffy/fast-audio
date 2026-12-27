import { useEffect, useRef, useState } from 'react';
import { AudioLines, BookOpen, Braces, ChartNoAxesColumn, ChevronDown, ChevronRight, Compass, Disc3, FileText, Github, Globe2, Library, Menu, NotebookPen, Orbit, Search, Sparkle, Sun, X } from 'lucide-react';
import { languages, localeTag, ui, words, type Lang } from '../data/i18n';
import { href, pages, referencePages, saveLanguage, tutorials, type Page } from '../data/pages';
import { repository } from '../data/release';

const observatory = words('Sound observatory', '声音观测台', '音の観測所');
const exhibition = words('Exhibition', '展览', '展示');
const overview = words('Overview', '总览', '概要');
const searchLabel = words('Search the atlas', '搜索星图', '星図を検索');

const galleries = [
  { page: '', label: overview, icon: Compass },
  { page: 'signals', label: words('Signal archive', '信号档案', '音のアーカイブ'), icon: Disc3 },
  { page: 'journal', label: words('Field journal', '观测手记', '観測ノート'), icon: NotebookPen },
] as const;
const library = [
  { page: 'docs/install', label: ui.docs, icon: BookOpen },
  { page: 'tutorials', label: ui.tutorials, icon: Library },
  { page: 'docs/api', label: ui.reference, icon: Braces },
  { page: 'benchmarks', label: ui.benchmarks, icon: ChartNoAxesColumn },
] as const;

const docGroups = [
  { title: ui.start, icon: BookOpen, links: ['docs/install'] },
  { title: ui.tutorials, icon: Library, links: ['tutorials', ...tutorials] },
  { title: words('API & reference', 'API 与参考', 'API・リファレンス'), icon: Braces, links: referencePages },
  { title: ui.benchmarks, icon: ChartNoAxesColumn, links: ['benchmarks'] },
] satisfies { title: typeof ui.docs; icon: typeof BookOpen; links: Page[] }[];

function DocDirectory({ lang, path, onNavigate }: { lang: Lang; path: string; onNavigate: () => void }) {
  return <nav className="doc-directory" aria-label={ui.docMenu[lang]}>
    <a className="return-to-atlas" href={href(lang)} onClick={onNavigate}><Orbit size={17}/>
      {words('Back to Sonic Atlas', '返回声音星图', '音の星図へ戻る')[lang]}</a>
    {docGroups.map(({ title, icon: Icon, links }) => <section key={title.en}>
      <h2><Icon size={15}/>{title[lang]}</h2>
      <div>{links.map(link => <a key={link} href={href(lang, link)} onClick={onNavigate}
        aria-current={path === link ? 'page' : undefined}>{pages[link].title[lang]}</a>)}</div>
    </section>)}
  </nav>;
}

export function Brand({ lang, inLibrary = false }: { lang: Lang; inLibrary?: boolean }) {
  return <a href={href(lang)} className="wordmark" aria-label={'fast-audio · ' + ui.home[lang]}>
    <span className="brand-mark" aria-hidden="true"><Sparkle/></span>
    <span className="brand-name"><strong>fast-audio</strong><small>{(inLibrary ? ui.library : observatory)[lang]}</small></span>
  </a>;
}

function OrbitDrawing() {
  return <div className="rail-drawing" aria-hidden="true">
    <div className="star-orbits"><i/><i/><i/><i/><span/><b>✦</b></div>
  </div>;
}

export function Navbar({ lang, path, isLibrary }: { lang: Lang; path: string; isLibrary: boolean }) {
  const [query, setQuery] = useState('');
  const drawer = useRef<HTMLDialogElement>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const focusSearch = useRef<HTMLInputElement>(null);
  function openSearch() {
    drawer.current?.close();
    setQuery('');
    if (!dialog.current?.open) dialog.current?.showModal();
    focusSearch.current?.focus();
  }
  useEffect(() => {
    const shortcut = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        if (dialog.current?.open) dialog.current.close();
        else openSearch();
      }
    };
    window.addEventListener('keydown', shortcut);
    return () => window.removeEventListener('keydown', shortcut);
  }, []);
  useEffect(() => { drawer.current?.close(); dialog.current?.close(); }, [path, lang]);
  const tokens = query.toLocaleLowerCase().trim().split(/\s+/).filter(Boolean);
  const found = (Object.keys(pages) as Page[]).filter(page => {
    const entry = pages[page];
    const text = [...Object.values(entry.title), ...Object.values(entry.desc), entry.terms].join(' ').toLocaleLowerCase();
    return tokens.every(token => text.includes(token));
  });
  const breadcrumb = (isLibrary ? pages[path as Page]?.title : galleries.find(item => item.page === path)?.label)?.[lang] ?? '404';
  const menuLabel = (isLibrary ? ui.docMenu : ui.menu)[lang];
  const searchName = (isLibrary ? ui.searchDocs : searchLabel)[lang];

  function navigation() {
    if (isLibrary) return <DocDirectory lang={lang} path={path} onNavigate={() => drawer.current?.close()}/>;
    return <nav className="rail-links" aria-label={ui.menu[lang]}>
      {[{ title: exhibition, links: galleries }, { title: ui.library, links: library }].map(group =>
        <section key={group.title.en}><h2 className="micro">{group.title[lang]}</h2>
          {group.links.map(({ page, label, icon: Icon }) => {
            const active = path === page;
            return <a key={page} href={href(lang, page)} aria-current={active ? 'location' : undefined} onClick={() => drawer.current?.close()}>
              <Icon size={17}/><span>{label[lang]}</span>{active && <Sparkle className="active-star" size={11}/>}</a>;
          })}
        </section>)}
    </nav>;
  }
  function language() {
    return <label className="language"><Globe2 size={17}/><select aria-label={ui.language[lang]} value={lang} onChange={event => {
      const value = event.target.value as Lang;
      saveLanguage(value); location.hash = href(value, path);
    }}>{(Object.keys(languages) as Lang[]).map(code => <option key={code} value={code} lang={localeTag[code]}>{languages[code]}</option>)}</select><ChevronDown size={14}/></label>;
  }

  return <>
    <a href="#main-content" className="skip-link" onClick={event => { event.preventDefault(); document.getElementById('main-content')?.focus(); }}>{ui.skip[lang]}</a>
    <aside className="sidebar"><Brand lang={lang} inLibrary={isLibrary}/>{navigation()}{!isLibrary && <OrbitDrawing/>}<div className="rail-foot">{language()}</div></aside>
    <header className="topbar">
      <div className="frame top-inner">
        <div className="top-mobile"><button className={isLibrary ? 'doc-menu-button' : 'icon-btn'} aria-label={menuLabel} aria-haspopup="dialog" onClick={() => drawer.current?.showModal()}><Menu/>{isLibrary && menuLabel}</button>{!isLibrary && <Brand lang={lang}/>}</div>
        <nav className="top-path" aria-label={words('Breadcrumb', '所在位置', 'パンくずリスト')[lang]}>
          {isLibrary ? <BookOpen size={17}/> : <Sun size={17}/>}<a href={href(lang, isLibrary ? 'docs/install' : '')}>{(isLibrary ? ui.library : observatory)[lang]}</a><span aria-hidden="true">/</span><strong aria-current="page">{breadcrumb}</strong>
        </nav>
        <div className="top-tools"><button className="search-trigger" onClick={openSearch} aria-label={searchName}><Search size={16}/><span>{ui.search[lang]}</span><kbd>{/Mac|iPhone|iPad/.test(navigator.platform) ? '⌘ K' : 'Ctrl K'}</kbd></button>
          <a className="repo-link" aria-label="GitHub" title="GitHub" href={repository}><Github size={18}/><span>GitHub</span></a></div>
      </div>
    </header>
    <dialog ref={drawer} className="nav-drawer" aria-label={menuLabel} onClick={e => { if (e.target === e.currentTarget) drawer.current?.close(); }}>
      <div className="drawer-inner"><div className="drawer-head"><Brand lang={lang} inLibrary={isLibrary}/><button className="icon-btn" onClick={() => drawer.current?.close()} aria-label={ui.close[lang]}><X/></button></div>{navigation()}<div className="rail-foot">{language()}</div></div>
    </dialog>
    <dialog ref={dialog} className="search-dialog" aria-label={searchName} onClick={e => { if (e.target === e.currentTarget) dialog.current?.close(); }}>
      <div className="search-sheet">
        <div className="search-entry"><Search/><input ref={focusSearch} aria-label={searchName} placeholder={searchName} value={query} onChange={e => setQuery(e.target.value)} onKeyDown={e => {
          if (e.key === 'Enter' && found.length) { location.hash = href(lang, found[0]); dialog.current?.close(); }
          if (e.key === 'ArrowDown') { e.preventDefault(); dialog.current?.querySelector<HTMLAnchorElement>('.search-results a')?.focus(); }
        }}/><button className="icon-btn" onClick={() => dialog.current?.close()} aria-label={ui.close[lang]}><X size={19}/></button></div>
        <div className="search-results"><p className="micro">{(query ? words('Results', '搜索结果', '検索結果') : words('Explore', '浏览', 'ページ一覧'))[lang]}</p>
          {found.map(page => <a href={href(lang, page)} key={page} onClick={() => dialog.current?.close()}>{page === '' ? <Orbit/> : page === 'signals' ? <AudioLines/> : <FileText/>}<span><strong>{pages[page].title[lang]}</strong><small>{pages[page].desc[lang]}</small></span><ChevronRight size={14}/></a>)}
          {!found.length && <p className="empty">{ui.noResults[lang]}</p>}
        </div>
      </div>
    </dialog>
  </>;
}
