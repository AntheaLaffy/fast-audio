import { Aperture, Headphones, Maximize2, Pause, Play } from 'lucide-react';
import { href } from '../data/pages';
import { artSet, artUrl } from '../data/signals';
import { words, type Lang } from '../data/i18n';

export function Hero({ lang, playing, onPlay, onExpand }: {
  lang: Lang; playing: boolean; onPlay: () => void; onExpand: () => void;
}) {
  const title = { en: ['Sonic', 'Atlas'], zh: ['声音', '星图'], ja: ['音の', '星図'] }[lang];
  return <section className="atlas-hero" aria-labelledby="atlas-title">
    <img className="hero-sky" alt="" width="3840" height="2160" fetchPriority="high"
      src={artUrl('observatory', 1600)} srcSet={artSet('observatory')}
      sizes="(max-width: 850px) 100vw, (max-width: 1700px) calc(100vw - 275px), 1420px"/>
    <div className="hero-stars" aria-hidden="true"><i/><i/><i/></div>
    <div className="hero-copy">
      <p className="eyebrow hero-label"><span/>{words('An audiovisual exhibition', '一场视听展览', '音と光の展覧会')[lang]}</p>
      <h1 id="atlas-title">{title[0]}{lang === 'en' ? ' ' : ''}<em>{title[1]}</em></h1>
      <p className="hero-intro">{words(
        'An atlas for the ears. Drift through three imagined skies, each with a sound of its own.',
        '戴上耳机，穿过三片想象中的星域。\n每一处，都有自己的声音。',
        '三つの架空の星空を、耳で旅する。そこには、それぞれの空だけが奏でる音があります。')[lang]}</p>
      <div className="hero-actions">
        <button className="primary-action" onClick={onPlay}>{playing ? <Pause/> : <Play/>}
          {(playing ? words('Pause listening', '暂停聆听', '一時停止') : words('Start listening', '开始聆听', '聴いてみる'))[lang]}</button>
        <a className="quiet-action" href={href(lang, 'signals')}><Headphones/>{words('Signal archive', '信号档案', '音のアーカイブ')[lang]}</a>
      </div>
    </div>
    <button className="art-credit" onClick={onExpand} aria-label={words('View The Orrery artwork in 4K', '查看星辰仪 4K 画作', '天球儀の作品を 4K で見る')[lang]}>
      <Aperture size={14}/><span>{words('The Orrery', '星辰仪', '天球儀')[lang]}</span><Maximize2 size={12}/>
    </button>
  </section>;
}
