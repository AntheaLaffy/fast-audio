import { words, type Lang } from './i18n';

export const pages = {
  '': { title: words('Sonic Atlas', '声音星图', '音の星図'), desc: words('Explore three imagined skies through original soundscapes and celestial artwork.', '穿过三片想象中的星域，欣赏星空画作与合成声景。', '三つの架空の星空を、音景と天体のアートで巡る。'), terms: 'home overview exhibition atlas 展览 总览 星图 星図' },
  signals: { title: words('Signal archive', '信号档案', '音のアーカイブ'), desc: words('Choose a soundscape. Each comes with an original stereo composition and a celestial study to view in 4K.', '选一段声景。每段都配有一首原创立体声作品和一幅可以放大至 4K 的星空画作。', '音景をひとつ選んでください。ステレオの楽曲と、4K で鑑賞できる天体の作品が組になっています。'), terms: 'listen music gallery velvet nebula orbital echo solar bloom 试听 丝绒星云 轨道回声 日珥绽放 音景 音楽' },
  journal: { title: words('Field journal', '观测手记', '観測ノート'), desc: words('A listening companion to the atlas. Follow a chord, catch a reflection and find the pulse beneath the surface.', '这是一份星图聆听指南。沿着和弦寻找泛音，捕捉回声，听见恒星表面的脉动。', '星図を耳で読み解くためのノート。和音を追い、反響を捉え、星の表面に潜む脈を探ります。'), terms: 'composition field notes production envelopes overtones delay synthesis 手记 合成 回声 倍音 観察' },
  'docs/install': { title: words("Set up fast-audio", "搭建 fast-audio 环境", "fast-audio をセットアップ"), desc: words("Choose where the computation will run. The commands below adapt to your machine.", "选定运行计算的硬件，下方命令会随配置更新。", "計算を実行する環境を選ぶと、設定に合わせたコマンドが表示されます。"), terms: 'install setup cargo rust quick start CUDA cuDNN oneDNN MKL 安装 快速上手 インストール セットアップ' },
  tutorials: { title: words("The signal lab", "声音实验室", "音の実験室"), desc: words("Pick an experiment, run its Rust example and change one parameter to see what happens.", "选一个实验，运行 Rust 示例，改动一个参数后观察结果。", "実験を選んで Rust コードを動かし、パラメーターを 1 つ変えて結果を確かめましょう。"), terms: 'examples guide 学习 示例 初心者 入門' },
  'tutorials/tensors': { title: words("Weight the samples", "给采样点加权", "サンプルを重み付けする"), desc: words("Multiply two rows of samples by a column of weights and inspect the output tensor.", "让两行采样点与一列权重相乘，观察输出张量。", "2 行のサンプルに重みの列を掛け、出力テンソルを調べます。"), terms:'Tensor Cpu::Reference matmul matrix beginner 矩阵 入門 行列積' },
  'tutorials/spectrum': { title: words("Rebuild a waveform", "从频谱还原波形", "スペクトルから波形を復元"), desc: words("Split a signal into frequency bins, then measure how closely it comes back.", "将信号拆成频率分量，再测量重建波形与原信号的误差。", "信号を周波数成分に分け、復元した波形が元の信号にどれだけ近いか測ります。"), terms:'audio STFT ISTFT FFT window Hann spectrum 频谱 逆变换 フーリエ 窓' },
  'tutorials/training': { title: words("Learn a gain", "让模型学会增益", "ゲインを学習する"), desc: words("Fit one parameter to a target waveform and watch the gain converge to two.", "用目标波形拟合一个参数，观察增益如何逐步接近 2。", "目標波形にパラメーターを 1 つ当てはめ、ゲインが 2 に近づく様子を観察します。"), terms:'autograd tape SGD backward gradients optimization 自动微分 梯度 勾配 学習' },
  'docs/api': { title: words("Rust API", "Rust API", "Rust API"), desc: words("Find a type or method, inspect its signature, then see how it fits into a working example.", "搜索类型或方法，展开签名，再到示例中看实际用法。", "型やメソッドのシグネチャを調べ、実際のコード例で使い方を確認します。"), terms:'Tensor Shared Layout Tracked Builder SavedValue cuda Tape code reference nvrtc 示例 代码 リファレンス' },
  'docs/operators': { title: words("Operator support", "算子支持情况", "演算の対応状況"), desc: words("Check which operations and gradients run on each backend before choosing a model.", "构建模型前，先按后端查找可用算子及其梯度支持。", "モデルを組む前に、各バックエンドで使える演算と勾配を調べます。"), terms:'coverage support STFT SDPA SdpaMask packed sliding window RoPE YaRN StepControlBlock Bmm GRU Softmax Conv LayerNorm AdamW Complex64 backward 支持 矩阵 掩码 打包 対応' },
  'docs/architecture': { title: words("Execution path", "计算执行路径", "計算の実行経路"), desc: words("Trace a tensor from storage to a scheduled CPU or GPU operation. Select a layer to inspect it.", "沿着张量从存储走向 CPU 或 GPU 的路径，点选每一层查看细节。", "ストレージから CPU や GPU 上の演算まで、層を選んで実行の流れをたどります。"), terms:'layout storage execution fusion workspace graph 内存 融合 メモリ 実行' },
  'benchmarks': { title: words("Compare workloads", "比较实测负载", "実測値を比較する"), desc: words("Compare paired operator, indexing and training-step measurements across CPU and GPU hardware, inspect speedups or download the dated receipts.", "比较 CPU 和 GPU 上算子、索引及训练步骤的配对测量，查看加速比或下载带日期的原始记录。", "CPU と GPU で演算、インデックス、学習ステップの実測値を比較し、速度比の確認や日付付きレシートをダウンロードできます。"), terms:'performance PyTorch NVIDIA L4 RTX 3090 RTX 4090 T4 Intel CPU CUDA Graph flex_attention timings latency B2 B3 indexing embedding gather scatter_add packed mask sliding window RoPE YaRN 性能 延迟 速度 レイテンシ 索引 掩码 打包' },
  'docs/roadmap': { title: words("Development roadmap", "开发路线图", "開発ロードマップ"), desc: words("See which parts of the engine are verified and what work comes next.", "了解引擎中已经验证的能力，以及接下来要完成的工作。", "エンジンの検証済み機能と、次に予定している作業を確認します。"), terms:'plan development phases BF16 future 计划 进展 計画' },
} as const;

export type Page = keyof typeof pages;
export type Tutorial = 'tutorials/tensors' | 'tutorials/spectrum' | 'tutorials/training';
export const tutorials: Tutorial[] = ['tutorials/tensors', 'tutorials/spectrum', 'tutorials/training'];
export const referencePages: Page[] = ['docs/api', 'docs/operators', 'docs/architecture', 'docs/roadmap'];
export const href = (lang: Lang, page: string = '') => '#/' + lang + (page ? '/' + page : '');

const aliases: Record<string, Page> = { overview: '', why: 'tutorials', quickstart: 'docs/install', architecture: 'docs/architecture', api: 'docs/api', coverage: 'docs/operators', roadmap: 'docs/roadmap', benchmarks: 'benchmarks' };
const isLang = (value: string | null): value is Lang => value === 'en' || value === 'zh' || value === 'ja';
const preferenceKey = 'fast-audio-language';

function preferredLang(): Lang {
  try {
    const saved = localStorage.getItem(preferenceKey);
    if (isLang(saved)) return saved;
  } catch { /* Browser storage is optional. */ }
  for (const tag of navigator.languages) {
    const lang = tag.toLowerCase().split('-')[0];
    if (isLang(lang)) return lang;
  }
  return 'en';
}

export function saveLanguage(lang: Lang) {
  try { localStorage.setItem(preferenceKey, lang); } catch { /* The URL retains this choice. */ }
}

export function readRoute() {
  const hash = location.hash.slice(1).replace(/^\/+|\/+$/g, '');
  const [first, ...segments] = hash.split('/');
  const lang = isLang(first) ? first : preferredLang();
  const path = isLang(first) ? segments.join('/') : (Object.hasOwn(aliases, hash) ? aliases[hash] : hash);
  const page = Object.hasOwn(pages, path) ? path as Page : null;
  return { lang, page, path };
}
