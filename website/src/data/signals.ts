import velvetAudio from '../assets/audio/velvet.mp3';
import orbitalAudio from '../assets/audio/orbital.mp3';
import solarAudio from '../assets/audio/solar.mp3';
import peaks from './signal-peaks.json';
import { words } from './i18n';

export const signals = [
  {
    id: 'velvet', title: words('Velvet Nebula', '丝绒星云', 'ベルベット星雲'),
    technique: words('Ambient', '氛围音景', 'アンビエント'),
    caption: words('A slow tide of shimmering overtones.', '层层泛音缓缓涌起，又隐入深空。', '幾重もの倍音が、潮のようにゆっくり満ちていく。'),
    note: words(
      'Follow the lowest note as the chord opens. Slightly detuned oscillators make the upper tones shimmer, while long fades let one chord dissolve into the next.',
      '先听低音，再听和弦慢慢舒展。两个振荡器之间细微的音高差让高音闪烁，缓慢的淡出让下一组和弦从余韵中浮现。',
      '和音が開くとき、いちばん低い音を追ってみてください。わずかに音程をずらした発振器が倍音を揺らし、長い余韻の中で次の和音が立ち上がります。'),
    alt: words('Turquoise filaments curling into an interstellar wave', '青绿色星云的纤维卷成一束星际浪潮', '星間の波を描く青緑色のフィラメント'),
    lesson: 'tutorials/spectrum', duration: 32, audio: velvetAudio, peaks: peaks.velvet,
  },
  {
    id: 'orbital', title: words('Orbital Echo', '轨道回声', '軌道のこだま'),
    technique: words('Echo', '立体回声', 'エコー'),
    caption: words('Glass-like notes trace a path from ear to ear.', '清透的铃音在双耳之间划出一道弧线。', 'ガラスのような音が、左右の耳のあいだを巡る。'),
    note: words(
      'Listen just after each bell. Its reflection arrives 380 milliseconds later on the opposite side. Each repeat grows quieter until it folds back into the melody.',
      '留意每个铃音之后的空隙。380 毫秒后，它的回声从另一侧传来，一次比一次轻，最后融进旋律。',
      'ベルが鳴った直後に耳を澄ませてください。380 ミリ秒遅れて反対側から反響が届きます。反復するたび音が小さくなり、旋律に溶けていきます。'),
    alt: words('A lavender planet encircled by thin luminous rings', '淡紫色行星被薄而明亮的行星环环绕', '細い光の環をまとった薄紫色の惑星'),
    lesson: 'tutorials/tensors', duration: 28, audio: orbitalAudio, peaks: peaks.orbital,
  },
  {
    id: 'solar', title: words('Solar Bloom', '日珥绽放', '太陽の花'),
    technique: words('Pulse', '脉冲节奏', 'パルス'),
    caption: words('Low pulses meet a spray of bright harmonics.', '低频脉冲跃起，碰上四散的明亮泛音。', '低いパルスと散らばる明るい倍音が出会う。'),
    note: words(
      'The low pulse begins with a short pitch sweep. Listen for the bright offbeat notes between pulses and a soft burst of filtered noise every four beats.',
      '每个低频脉冲以短促的滑音起头。两次脉冲之间藏着明亮的弱拍铃音，每四拍还能听到一阵经过滤波的沙沙声。',
      '低いパルスは短いピッチ変化から始まります。拍のすきまの高い音と、4 拍ごとに聞こえるフィルターを通したノイズに耳を澄ませてください。'),
    alt: words('A loop of golden plasma lifting from a red stellar surface', '一束金色等离子体从红色恒星表面高高拱起', '赤い恒星の表面に立ちのぼる金色のプラズマ'),
    lesson: 'tutorials/training', duration: 24, audio: solarAudio, peaks: peaks.solar,
  },
] as const;

export const artworks = [
  {
    id: 'observatory',
    title: words('The Orrery', '星辰仪', '天球儀'),
    alt: words('A brass orrery turns around a bright star in a violet nebula', '紫罗兰色星云里，黄铜星辰仪环绕着一颗明亮恒星', '紫の星雲の中、輝く星を囲む真鍮の天球儀'),
  },
  ...signals,
];
export type Art = (typeof artworks)[number];
export type Signal = (typeof signals)[number];

export const artUrl = (id: string, width: number) => new URL(`../assets/atlas/${id}-${width}.webp`, import.meta.url).href;
export const artSet = (id: string) => [720, 1600, 3840].map(width => artUrl(id, width) + ' ' + width + 'w').join(', ');
export const timecode = (seconds: number) => Math.floor(seconds / 60) + ':' + String(Math.floor(seconds % 60)).padStart(2, '0');
