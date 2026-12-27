import { useEffect, useRef, useState } from 'react';
import { AudioLines, Pause, Play, SkipBack, SkipForward, Volume2, VolumeX } from 'lucide-react';
import { artUrl, signals, timecode } from '../data/signals';
import { words, type Lang } from '../data/i18n';

export function useSignalPlayer() {
  const audio = useRef<HTMLAudioElement>(null);
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [muted, setMuted] = useState(false);
  const [failed, setFailed] = useState(false);
  const signal = signals[index];

  useEffect(() => {
    const el = audio.current;
    return () => { el?.pause(); };
  }, []);

  function select(next: number, start: boolean) {
    const el = audio.current;
    if (!el) return;
    setFailed(false);
    if (next !== index) {
      el.src = signals[next].audio;
      setIndex(next);
      setElapsed(0);
    } else if (el.error) el.load();
    if (start) {
      void el.play().catch((error: DOMException) => {
        if (error.name !== 'AbortError') setFailed(true);
      });
    } else el.pause();
  }

  function toggle(target = index) {
    select(target, target !== index || !!audio.current?.paused);
  }

  function seek(value: number) {
    const el = audio.current;
    if (!el) return;
    el.currentTime = value;
    setElapsed(value);
  }

  const element = <audio ref={audio} src={signals[0].audio} preload="metadata" muted={muted}
    onPlaying={() => setPlaying(true)} onPause={() => setPlaying(false)}
    onTimeUpdate={event => setElapsed(event.currentTarget.currentTime)}
    onError={() => { setFailed(true); setPlaying(false); }}
    onEnded={() => { if (index + 1 < signals.length) select(index + 1, true); else setPlaying(false); }}/>;

  return { signal, index, elapsed, playing, muted, failed, element, toggle, seek,
    skip: (direction: number) => select((index + direction + signals.length) % signals.length, playing),
    toggleMute: () => setMuted(!muted) };
}

type Player = ReturnType<typeof useSignalPlayer>;

export function SignalPlayer({ player, lang }: { player: Player; lang: Lang }) {
  const { signal, elapsed, playing, muted } = player;
  const peak = Math.max(...signal.peaks);
  const progress = elapsed / signal.duration;
  const playLabel = (playing ? words('Pause', '暂停', '一時停止') : words('Play', '播放', '再生'))[lang];
  const prev = words('Previous signal', '上一个信号', '前の音')[lang];
  const next = words('Next signal', '下一个信号', '次の音')[lang];
  const muteLabel = (muted ? words('Unmute', '取消静音', 'ミュートを解除') : words('Mute', '静音', 'ミュート'))[lang];
  return <div className="deck-wrap">
    {player.element}
    <section className="deck" aria-label={words('Audio player', '音频播放器', 'オーディオプレーヤー')[lang]}>
      <img className="deck-cover" width={56} height={56} src={artUrl(signal.id, 720)} alt=""/>
      <div className="deck-title" aria-live="polite">
        <span className="micro"><AudioLines size={13}/>{(playing ? words('Now playing', '正在播放', '再生中') : words('On the player', '当前曲目', '選択中の曲'))[lang]}</span>
        <strong>{signal.title[lang]}</strong>
      </div>
      <div className="transport">
        <button className="icon-btn skip" aria-label={prev} title={prev} onClick={() => player.skip(-1)}><SkipBack/></button>
        <button className="deck-play" aria-label={playLabel} title={playLabel} onClick={() => player.toggle()}>{playing ? <Pause/> : <Play/>}</button>
        <button className="icon-btn skip" aria-label={next} title={next} onClick={() => player.skip(1)}><SkipForward/></button>
      </div>
      <label className="wave-seek">
        <span className="wave-bars" aria-hidden="true">{signal.peaks.map((level, i) =>
          <i key={i} className={i / signal.peaks.length <= progress ? 'elapsed' : undefined}
            style={{ height: (9 + 91 * level / peak) + '%' }}/>)}</span>
        <input type="range" min={0} max={signal.duration} step={0.1} value={Math.min(elapsed, signal.duration)}
          aria-label={words('Seek through audio', '跳转播放位置', '再生位置')[lang]}
          aria-valuetext={timecode(elapsed) + ' / ' + timecode(signal.duration)}
          onChange={event => player.seek(Number(event.target.value))}/>
      </label>
      <span className="deck-time">{timecode(elapsed)} <i>/</i> {timecode(signal.duration)}</span>
      <button className="icon-btn volume" onClick={player.toggleMute} aria-label={muteLabel} title={muteLabel}>{muted ? <VolumeX/> : <Volume2/>}</button>
    </section>
    {player.failed && <p className="audio-error" role="status">{words('Audio could not load. Press play to retry.', '音频加载失败，点击播放重试。', '音声を読み込めませんでした。再生ボタンでもう一度お試しください。')[lang]}</p>}
  </div>;
}
