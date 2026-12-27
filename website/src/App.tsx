import { useEffect, useRef, useState } from 'react';
import { Navbar } from './components/Navbar';
import { Atlas } from './components/Atlas';
import { GuideCards } from './components/GuideCards';
import { BenchmarkArena } from './components/BenchmarkArena';
import { ArchitectureStack } from './components/ArchitectureStack';
import { CodeShowcase } from './components/CodeShowcase';
import { CoverageMatrix } from './components/CoverageMatrix';
import { RoadmapSection } from './components/RoadmapSection';
import { QuickStart } from './components/QuickStart';
import { TutorialPage } from './components/TutorialPage';
import { Footer } from './components/Footer';
import { href, pages, readRoute, type Tutorial } from './data/pages';
import { localeTag, ui, words } from './data/i18n';

export default function App() {
  const [{lang,page,path},setRoute] = useState(readRoute);
  const main = useRef<HTMLElement>(null);
  const previous = useRef(path);
  useEffect(() => {
    const sync = () => {
      const route = readRoute();
      if (location.hash !== href(route.lang,route.path)) history.replaceState(null,'',href(route.lang,route.path));
      setRoute(route);
    };
    sync();
    window.addEventListener('hashchange',sync);
    return () => window.removeEventListener('hashchange',sync);
  }, []);
  useEffect(() => {
    document.documentElement.lang = localeTag[lang];
    document.title = (page !== null ? pages[page].title[lang] : '404') + ' · fast-audio';
    if (page !== null) document.querySelector('meta[name="description"]')?.setAttribute('content',pages[page].desc[lang]);
    if (previous.current !== path) {
      main.current?.focus({preventScroll:true}); window.scrollTo(0,0); previous.current = path;
    }
  }, [lang,page,path]);

  const isLibrary = page !== null && page !== '' && page !== 'signals' && page !== 'journal';
  let content;
  if (page === '' || page === 'signals' || page === 'journal') content = <Atlas lang={lang} page={page}/>;
  else if (page === null) content = <div className="frame missing"><p className="eyebrow">404</p><h1>{words('Page not found','页面未找到','ページが見つかりません')[lang]}</h1><a className="text-link" href={href(lang)}>{ui.home[lang]}</a></div>;
  else {
    let body;
    switch (page) {
      case 'docs/install': body = <QuickStart lang={lang}/>; break;
      case 'docs/api': body = <CodeShowcase lang={lang}/>; break;
      case 'docs/architecture': body = <ArchitectureStack lang={lang}/>; break;
      case 'docs/operators': body = <CoverageMatrix lang={lang}/>; break;
      case 'docs/roadmap': body = <RoadmapSection lang={lang}/>; break;
      case 'benchmarks': body = <BenchmarkArena lang={lang}/>; break;
      case 'tutorials': body = <GuideCards lang={lang}/>; break;
      default: body = <TutorialPage lang={lang} page={page as Tutorial}/>;
    }
    content = <article className="frame doc-page" key={page}>
      {page !== 'docs/api' && <header className="doc-head"><h1>{pages[page].title[lang]}</h1><p>{pages[page].desc[lang]}</p></header>}
      {body}
    </article>;
  }
  return <div className={isLibrary ? 'library-shell' : undefined}><Navbar lang={lang} path={path} isLibrary={isLibrary}/><div className="workspace"><main id="main-content" tabIndex={-1} ref={main}>{content}</main><Footer lang={lang}/></div></div>;
}
