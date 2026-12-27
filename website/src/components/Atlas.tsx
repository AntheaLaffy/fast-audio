import { useEffect, useRef, useState } from 'react';
import { Aperture, AudioLines, BookOpen, ChevronLeft, ChevronRight, Headphones, Maximize2, NotebookPen, Pause, Play, Radio, Sparkle, X, ZoomIn } from 'lucide-react';
import { artSet, artUrl, artworks, signals, timecode, type Signal } from '../data/signals';
import { href, pages } from '../data/pages';
import { ui, words, type Lang } from '../data/i18n';
import { Hero } from './Hero';
import { AudioCanvas } from './AudioCanvas';
import { SignalPlayer, useSignalPlayer } from './SignalPlayer';

type AtlasPage = '' | 'signals' | 'journal';

function SignalCard({ signal, lang, playing, onListen, onExpand }: {
  signal: Signal; lang: Lang; playing: boolean; onListen: () => void; onExpand: () => void;
}) {
  const label = (playing ? words('Pause', '暂停', '一時停止') : words('Listen', '聆听', '聴く'))[lang] + ' · ' + signal.title[lang];
  return <article className={'signal-card signal-' + signal.id}>
    <div className="signal-visual">
      <button className="poster-button" onClick={onListen} aria-label={label}>
        <img src={artUrl(signal.id, 720)} srcSet={artSet(signal.id)} sizes="(max-width: 600px) calc(100vw - 40px), (max-width: 850px) 32vw, (max-width: 1690px) 25vw, 460px"
          width="720" height="405" alt={signal.alt[lang]} loading="lazy"/>
        <span className="cover-play">{playing ? <Pause/> : <Play/>}</span>
      </button>
      <button className="poster-expand" onClick={onExpand} aria-label={words('View artwork in 4K', '查看 4K 画作', '作品を 4K で見る')[lang] + ' · ' + signal.title[lang]}><Maximize2 size={15}/></button>
      <span className="poster-time">{timecode(signal.duration)}</span>
    </div>
    <div className="signal-body">
      <p className="micro signal-type"><i/>{signal.technique[lang]}</p>
      <h3><button onClick={onListen} aria-label={label}>{signal.title[lang]}</button></h3>
      <p>{signal.caption[lang]}</p>
    </div>
  </article>;
}

function ArtworkViewer({ index, lang, setIndex, onClose }: {
  index: number; lang: Lang; setIndex: (i: number) => void; onClose: () => void;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const art = artworks[index];
  useEffect(() => {
    const dialog = ref.current;
    dialog?.showModal();
    return () => { dialog?.close(); };
  }, []);
  const shift = (amount: number) => setIndex((index + amount + artworks.length) % artworks.length);
  return <dialog ref={ref} className="art-dialog" aria-label={art.title[lang]}
    onCancel={event => { event.preventDefault(); onClose(); }}
    onClick={event => { if (event.target === event.currentTarget) onClose(); }}
    onKeyDown={event => { if (event.key === 'ArrowRight') shift(1); if (event.key === 'ArrowLeft') shift(-1); }}>
    <figure>
      <img src={artUrl(art.id, 3840)} alt={art.alt[lang]} width="3840" height="2160"/>
      <figcaption>
        <div><Aperture/><strong>{art.title[lang]}</strong><small>3840 × 2160</small></div>
        <div>
          <a className="icon-btn" href={artUrl(art.id, 3840)} target="_blank" rel="noreferrer" aria-label={words('Open full-size image', '打开原尺寸图像', '原寸画像を開く')[lang]} title={words('Open full-size image', '打开原尺寸图像', '原寸画像を開く')[lang]}><ZoomIn/></a>
          <button className="icon-btn" onClick={() => shift(-1)} aria-label={words('Previous artwork', '上一幅画作', '前の作品')[lang]}><ChevronLeft/></button>
          <button className="icon-btn" onClick={() => shift(1)} aria-label={words('Next artwork', '下一幅画作', '次の作品')[lang]}><ChevronRight/></button>
          <button className="icon-btn" onClick={onClose} aria-label={ui.close[lang]}><X/></button>
        </div>
      </figcaption>
    </figure>
  </dialog>;
}

export function Atlas({ lang, page }: { lang: Lang; page: AtlasPage }) {
  const player = useSignalPlayer();
  const [view, setView] = useState<number | null>(null);
  const isJournal = page === 'journal';
  const isHome = page === '';
  return <div className="frame atlas">
    {isHome ? <Hero lang={lang} playing={player.playing} onPlay={() => player.toggle()} onExpand={() => setView(0)}/> :
      <header className="collection-heading"><p className="eyebrow"><span/>{words('The observatory', '声音观测台', '音の観測所')[lang]}</p>
        <h1>{pages[page].title[lang]}</h1><p>{pages[page].desc[lang]}</p></header>}
    <SignalPlayer lang={lang} player={player}/>
    {!isJournal ? <section className="signal-collection" aria-label={pages.signals.title[lang]}>
      {isHome && <div className="gallery-heading">
        <div><p className="eyebrow"><span/>{words('The listening room', '聆听室', 'リスニングルーム')[lang]}</p>
          <h2>{words('Signal archive', '信号档案', '音のアーカイブ')[lang]}</h2></div>
        <span className="gallery-count"><Headphones size={15}/>{words('3 soundscapes', '3 段声景', '3 つの音景')[lang]}</span>
      </div>}
      <div className="signal-grid">{signals.map((signal, i) =>
        <SignalCard key={signal.id} signal={signal} lang={lang} playing={player.playing && player.index === i}
          onListen={() => player.toggle(i)} onExpand={() => setView(i + 1)}/>)}</div>
      <a className="journal-link" href={href(lang, 'journal')}>
        <span className="journal-icon"><NotebookPen/></span>
        <span><strong>{pages.journal.title[lang]}</strong><small>{words('Listening notes from behind the three compositions.', '翻开手记，听听三段作品里的声音细节。', '三つの音景に耳を澄ますための制作ノート。')[lang]}</small></span>
        <BookOpen size={21}/>
      </a>
    </section> : <section className="journal-entries">
      {signals.map((signal, i) => <article className={'journal-entry signal-' + signal.id} key={signal.id}>
        <button className="entry-art" onClick={() => setView(i + 1)} aria-label={words('View artwork', '查看画作', '作品を見る')[lang] + ' · ' + signal.title[lang]}>
          <img src={artUrl(signal.id, 720)} alt={signal.alt[lang]} loading="lazy"/><Maximize2 size={17}/>
        </button>
        <div><p className="micro signal-type"><i/>{signal.technique[lang]}</p>
          <h2>{signal.title[lang]}</h2><p>{signal.note[lang]}</p>
          <div className="entry-links"><button onClick={() => player.toggle(i)}><AudioLines size={15}/>{(player.index === i && player.playing ? words('Pause', '暂停', '一時停止') : words('Listen', '聆听', '聴く'))[lang]}</button>
            <a href={href(lang, signal.lesson)}><BookOpen size={15}/>{pages[signal.lesson].title[lang]}</a></div>
        </div>
      </article>)}
      <section className="journal-lab"><div><p className="eyebrow"><Radio size={15}/>{words('Signal study', '频谱研究', '信号観察')[lang]}</p>
        <h2>{words('A spectrum in motion', '观察频谱的起伏', '動くスペクトル')[lang]}</h2><p>{words('Switch between three synthetic envelopes to inspect the ridges left by harmonics, formants and transients.', '切换三种合成包络，观察谐波、共振峰与瞬态在声谱上留下的纹路。', '三つの合成エンベロープを切り替え、倍音・フォルマント・過渡音がスペクトルに残す形を観察できます。')[lang]}</p><a className="sky-source" href="https://esahubble.org/images/heic1520a/">Veil Nebula · NASA, ESA, Hubble Heritage Team</a></div>
        <AudioCanvas lang={lang}/></section>
    </section>}
    <div className="end-rule" aria-hidden="true"><span/><Sparkle size={13}/><span/></div>
    {view !== null && <ArtworkViewer index={view} lang={lang} setIndex={setView} onClose={() => setView(null)}/>}
  </div>;
}
