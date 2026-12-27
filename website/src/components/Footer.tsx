import { Sparkle } from 'lucide-react';
import { href } from '../data/pages';
import { ui, words, type Lang } from '../data/i18n';
import { cratePage, repository } from '../data/release';

export function Footer({ lang }: { lang: Lang }) {
  return <footer className="site-footer frame">
    <a href={href(lang)}><Sparkle size={14}/>fast-audio</a>
    <span>{words('An open-source audio project', '开源音频项目', 'オープンソースの音声プロジェクト')[lang]}</span>
    <nav aria-label={ui.reference[lang]}><a href={href(lang, 'docs/install')}>{ui.docs[lang]}</a><a href={cratePage}>crates.io</a><a href={repository + '/blob/main/LICENSE'}>MITNC-1.1</a></nav>
  </footer>;
}
