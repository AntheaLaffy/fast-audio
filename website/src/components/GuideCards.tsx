import { useEffect, useRef } from 'react';
import { BookOpen } from 'lucide-react';
import { href, pages, tutorials, type Tutorial } from '../data/pages';
import type { Lang } from '../data/i18n';

const covers = {
  'tutorials/tensors': { color: 'tensor', method: 'matmul' },
  'tutorials/spectrum': { color: 'spectrum', method: 'STFT / ISTFT' },
  'tutorials/training': { color: 'training', method: 'autograd / SGD' },
} as const;

function drawTensor(ctx: CanvasRenderingContext2D) {
  const project = (x: number, y: number, z: number): [number, number] =>
    [180 + (x - y) * 13, 92 + (x + y - 6) * 4.5 - z * 8.4];
  for (let z = 0; z < 7; z++) {
    const plate = new Path2D();
    plate.moveTo(...project(0, 0, z));
    plate.lineTo(...project(6, 0, z));
    plate.lineTo(...project(6, 6, z));
    plate.lineTo(...project(0, 6, z));
    plate.closePath();
    const film = ctx.createLinearGradient(102, 0, 258, 110);
    film.addColorStop(0, 'rgba(162, 245, 255, .52)');
    film.addColorStop(0.53, 'rgba(64, 158, 196, .44)');
    film.addColorStop(1, 'rgba(12, 53, 92, .86)');
    ctx.fillStyle = film;
    ctx.fill(plate);
    ctx.strokeStyle = z === 6 ? '#caefff' : 'rgba(140, 221, 246, .72)';
    ctx.lineWidth = z === 6 ? 1.35 : 0.85;
    ctx.stroke(plate);
    if (z === 6) {
      ctx.lineWidth = 0.6;
      for (let i = 1; i < 6; i++) {
        ctx.beginPath();
        ctx.moveTo(...project(i, 0, z)); ctx.lineTo(...project(i, 6, z));
        ctx.moveTo(...project(0, i, z)); ctx.lineTo(...project(6, i, z));
        ctx.stroke();
      }
    }
  }
}

function drawSpectrum(ctx: CanvasRenderingContext2D) {
  for (let row = 0; row < 20; row++) {
    const depth = row / 19;
    ctx.beginPath();
    for (let step = 0; step <= 240; step++) {
      const t = step / 240;
      const envelope = Math.sin(Math.PI * t) ** 1.35;
      const pulse = Math.sin(t * 15.4 - depth * 4.3) * Math.cos(t * 6.1 + depth * 0.9);
      const x = 21 + t * 318;
      const y = 55 + depth * 30 - pulse * envelope * 53;
      if (step === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = 'hsla(' + (235 + depth * 43) + ', 90%, ' + (82 - depth * 6) + '%, ' + (0.45 + depth * 0.5) + ')';
    ctx.lineWidth = 1.05;
    ctx.stroke();
  }
}

function drawTraining(ctx: CanvasRenderingContext2D) {
  const layers = [[56, 2], [132, 4], [210, 3], [300, 1]];
  const nodes = layers.map(([x, count]) =>
    Array.from({ length: count }, (_, i) => ({ x, y: 66 + (i - (count - 1) / 2) * 23 })));
  for (let layer = 1; layer < nodes.length; layer++) {
    for (const from of nodes[layer - 1]) {
      for (const to of nodes[layer]) {
        ctx.beginPath();
        ctx.moveTo(from.x, from.y);
        ctx.bezierCurveTo(from.x + 36, from.y, to.x - 36, to.y, to.x, to.y);
        ctx.strokeStyle = to.y === nodes[layer][0].y || from.y === nodes[layer - 1][0].y
          ? '#ffc79f' : 'rgba(216, 150, 152, .5)';
        ctx.lineWidth = 0.95;
        ctx.stroke();
      }
    }
  }
  for (const layer of nodes) {
    for (const { x, y } of layer) {
      const glow = ctx.createRadialGradient(x, y, 0, x, y, 10);
      glow.addColorStop(0, '#fff1cb'); glow.addColorStop(0.28, '#ffc4a4'); glow.addColorStop(1, 'rgba(249, 145, 121, 0)');
      ctx.fillStyle = glow; ctx.fillRect(x - 10, y - 10, 20, 20);
      ctx.beginPath(); ctx.arc(x, y, 2.2, 0, 2 * Math.PI); ctx.fillStyle = '#fff2d5'; ctx.fill();
    }
  }
}

function GuideArt({ page }: { page: Tutorial }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const ctx = ref.current?.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(3, 0, 0, 3, 0, 0);
    ctx.clearRect(0, 0, 360, 132);
    if (page === 'tutorials/tensors') drawTensor(ctx);
    else if (page === 'tutorials/spectrum') drawSpectrum(ctx);
    else drawTraining(ctx);
  }, [page]);
  return <div className={'guide-art art-' + covers[page].color} aria-hidden="true">
    <canvas width={1080} height={396} ref={ref}/>
  </div>;
}

export function GuideCards({ lang }: { lang: Lang }) {
  return <div className="guide-cards">{tutorials.map(page =>
    <a key={page} className={'guide-card card-' + covers[page].color} href={href(lang, page)}>
      <GuideArt page={page}/>
      <div className="guide-body">
        <div className="card-method"><i aria-hidden="true"/>{covers[page].method}</div>
        <h3>{pages[page].title[lang]}<BookOpen size={17}/></h3>
        <p>{pages[page].desc[lang]}</p>
      </div>
    </a>)}</div>;
}
