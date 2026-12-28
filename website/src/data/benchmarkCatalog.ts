import { words, type Lang } from './i18n';

export type CapabilityId =
  | 'training'
  | 'audio-dsp'
  | 'attention'
  | 'matmul'
  | 'indexing'
  | 'precision-layout';

export interface ComparisonEntry {
  mode: string;
  rawMode: string;
  cleanMode: string;
  precision: string;
  otherUs: number;
  speedup: number;
  isSyntheticBest?: boolean;
}

export interface Diagnostics {
  p95Us?: number;
  p99Us?: number;
  gbps?: number;
  tflops?: number;
  workspaceBytes?: number;
  trackedBytes?: number;
}

export interface ReceiptCase {
  name: string;
  kind: string;
  fastAudioUs: number;
  comparisons: ComparisonEntry[];
  diagnostics?: Diagnostics;
}

export interface CalibrationRow {
  name: string;
  fastAudioUs: number;
  p95Us?: number;
  p99Us?: number;
  gbps?: number;
  tflops?: number;
  workspaceBytes?: number;
  trackedBytes?: number;
}

export interface ReceiptRecord {
  id: string;
  suite: string;
  device: string;
  scope: string;
  comparisonLabel: string;
  status: string;
  publishable: boolean;
  measuredAt: string;
  measuredAtIso?: string;
  dateBasis: string;
  torchVersion: string | null;
  cudaVersion: string | null;
  cudnnVersion?: string | null;
  arch?: string | null;
  threads?: number | null;
  blocks: number | null;
  warmup: number | null;
  iters: number | null;
  parityPassed?: boolean | null;
  ceilingGbps?: number | null;
  source: string;
  sourceSha256: string;
  sourceRetained: boolean;
  commit: string;
  protocolId: string;
  runId: string;
  cases: ReceiptCase[];
  calibrations?: CalibrationRow[];
}

export interface HistoryCasePoint {
  fastAudioUs: number;
  strongestUs: number;
  speedup: number;
}

export interface HistoryEntry {
  runId: string;
  measuredAt: string;
  commit: string;
  cases: Record<string, HistoryCasePoint>;
}

export interface BenchmarkBundle {
  generatorVersion: number;
  receipts: ReceiptRecord[];
  history: Record<string, HistoryEntry[]>;
  archived: ReceiptRecord[];
}

export interface CapabilityMeta {
  id: CapabilityId;
  index: string;
  title: Record<Lang, string>;
  tagline: Record<Lang, string>;
  explain: Record<Lang, string>;
  metricHint: Record<Lang, string>;
  tags: Record<Lang, string[]>;
}

export const CAPABILITIES: CapabilityMeta[] = [
  {
    id: 'training',
    index: '01',
    title: words('Full training steps', '完整训练步', '学習ステップ全体'),
    tagline: words(
      'Forward, backward, and optimizer update timed as one step',
      '前向、反向与参数更新一并计时的整步速度',
      '順伝播・逆伝播・更新まで含めた 1 ステップ',
    ),
    explain: words(
      'These benchmarks time a complete learning step rather than an isolated layer—showing how graph fusion, memory reuse, and CUDA Graphs translate into real model training speed.',
      '这里测的是模型真正学一步的端到端耗时，包含前向、反向与 SGD/AdamW 更新，用来反映算子融合、显存复用与 CUDA Graph 带来的真实训练提速。',
      '単一の層ではなく、順伝播・逆伝播・SGD/AdamW 更新を含む学習 1 ステップ全体を計測しています。融合やメモリ再利用の実効性能がわかります。',
    ),
    metricHint: words(
      'Focus on step latency, tracked memory, and TFLOPS on larger models.',
      '重点关注整步耗时、显存占用（tracked）与大模型算力（TFLOPS）。',
      '1 ステップの時間、追跡メモリ、大規模モデルでの TFLOPS に注目してください。',
    ),
    tags: {
      en: ['Audio Transformer', 'SwiGLU / MLP', 'DAC Conv1d', 'RVQ STE', 'Packed RoPE+SDPA'],
      zh: ['音频 Transformer', 'SwiGLU / MLP', 'DAC 卷积', 'RVQ 量化训练', '打包变长训练'],
      ja: ['音声 Transformer', 'SwiGLU / MLP', 'DAC Conv1d', 'RVQ 量子化学習', 'パック RoPE+SDPA'],
    },
  },
  {
    id: 'audio-dsp',
    index: '02',
    title: words('Waveforms & spectra', '波形与复数频谱', '波形と複素スペクトル'),
    tagline: words(
      'Convolutions for codecs and complex math for phase-aware audio',
      '编解码器卷积与保留相位信息的复数频谱运算',
      'コーデック向け畳み込みと位相を保つ複素スペクトル演算',
    ),
    explain: words(
      'Audio models work with both raw time-domain waves (1D/transposed convolutions) and STFT spectrograms (2D convolutions and complex64 phase/magnitude ops).',
      '音频模型既要处理时域波形（一维与转置卷积，如 DAC 编解码器），也要处理带相位的频谱图（二维 UNet 卷积与 Complex64 复数滤波）。',
      '音声モデルは時間波形（1D/転置畳み込み）と、位相を持つ STFT スペクトル（2D 畳み込み・Complex64 演算）の両方を扱います。',
    ),
    metricHint: words(
      'Compare convolutions on TFLOPS vs cuDNN; compare complex ops on GB/s memory bandwidth.',
      '卷积重点看 TFLOPS 与 cuDNN 对比；复数运算多为访存型，重点看 GB/s 带宽。',
      '畳み込みは TFLOPS と cuDNN 比較、複素演算は GB/s のメモリ帯域が鍵です。',
    ),
    tags: {
      en: ['Conv1d / ConvT1d', 'UNet Conv2d', 'Complex64', 'Spectral filter'],
      zh: ['DAC 编解码', 'UNet 降噪', '复数相位', '频谱滤波'],
      ja: ['DAC コーデック', 'UNet ノイズ除去', 'Complex64', '周波数フィルタ'],
    },
  },
  {
    id: 'attention',
    index: '03',
    title: words('Attention & sequence', '注意力与序列理解', 'アテンションと系列'),
    tagline: words(
      'FlashAttention-2, masked/packed SDPA, extended RoPE, and norms',
      '长音频上下文、块稀疏/打包注意力、扩展 RoPE 与归一化',
      'FlashAttention-2、マスク・パック SDPA、拡張 RoPE、正規化',
    ),
    explain: words(
      'Sequence blocks let an audio model connect syllables across seconds of sound. Covers MHA/GQA FlashAttention-2 (T=512–4096), block-skipping sliding/chunk/packed/bool/bias masks, Interleaved/YaRN RoPE, RMSNorm, Softmax, and CrossEntropy.',
      '序列模块决定模型能否记住几秒钟语音里的前后文。覆盖长度 T=512 到 4096 的 FlashAttention-2、滑动窗口/流式分块/变长打包/布尔与加性偏置注意力、Interleaved/YaRN RoPE、归一化与交叉熵损失。',
      '音声の前後関係をつなぐ系列処理です。FlashAttention-2（T=512〜4096）、スライディング窓・チャンク・可変長パック・ブール/加算バイアス SDPA、拡張 RoPE、RMSNorm、Softmax、交差エントロピーを含みます。',
    ),
    metricHint: words(
      'Check how block-sparse masks skip empty tiles vs flex_attention, and how latency scales with length T.',
      '对比块稀疏掩码相对 PyTorch flex_attention 跳过的无效计算，以及耗时随序列长度 T 的增长趋势。',
      'ブロック疎マスクによるタイルスキップ効果（対 flex_attention）と系列長 T に応じた時間の伸びを確認できます。',
    ),
    tags: {
      en: ['FlashAttention-2', 'Masked / Packed SDPA', 'Sliding / Chunk', 'YaRN / Packed RoPE'],
      zh: ['FlashAttention-2', '变长打包 / 掩码', '滑动窗口 / 分块', 'YaRN / 交错 RoPE'],
      ja: ['FlashAttention-2', 'マスク・パック SDPA', '窓・チャンク', 'YaRN・パック RoPE'],
    },
  },
  {
    id: 'matmul',
    index: '04',
    title: words('Matmul & streaming', '核心矩阵与流式解码', '行列積と逐次デコード'),
    tagline: words(
      'High-throughput GEMM for batch training, low-latency GEMV for live output',
      '大批量训练吞吐（GEMM）与低延迟逐帧生成（GEMV）',
      '学習向け高スループット GEMM と実時間生成向け GEMV',
    ),
    explain: words(
      'Matrix multiplications do the heavy lifting in neural nets. Large batches (M=512–4096) saturate Tensor Cores; tiny batches (M=1–4) simulate live streaming audio where memory speed sets the pace.',
      '矩阵乘是神经网络的计算主引擎。大批量（M=512–4096）榨干 Tensor Core 算力；小批量（M=1–4）模拟实时逐帧发声，此时显存读取速度决定是否卡顿。',
      'ニューラルネットの主力演算です。大バッチ（M=512〜4096）は Tensor Core、小バッチ（M=1〜4）は実時間ストリーミングのメモリ帯域が律速します。',
    ),
    metricHint: words(
      'Judge GEMM by TFLOPS and fused Bias/GELU/SiLU; judge GEMV by GB/s vs hardware ceiling.',
      'GEMM 看 TFLOPS 与融合激活收益；GEMV 看 GB/s 是否逼近显存带宽上限。',
      'GEMM は TFLOPS と融合活性化、GEMV は物理帯域上限に対する GB/s が指標です。',
    ),
    tags: {
      en: ['cuBLASLt BF16', 'Fused SiLU/GELU', 'M=1..4 GEMV', 'Batched Matmul'],
      zh: ['批量矩阵乘', '融合激活', '实时流式解码', '分批 BMM'],
      ja: ['cuBLASLt BF16', '活性化融合', 'M=1..4 GEMV', 'バッチ行列積'],
    },
  },
  {
    id: 'indexing',
    index: '05',
    title: words('Codebooks & indexing', '码本与索引查找', 'コードブックと索引'),
    tagline: words(
      'Dictionary lookup and deterministic conflict-free gradient updates',
      '离散音频码本查表，以及无竞态、可复现的反向梯度累加',
      '離散音声コードブックの参照と、競合のない決定的な勾配更新',
    ),
    explain: words(
      'Neural audio codecs like EnCodec and DAC turn sound into discrete codebook tokens. Fast embedding lookup and deterministic scatter-add ensure many tokens hitting the same entry stay fast and reproducible.',
      '像 EnCodec、DAC 这类音频编解码器会把声音压缩成离散码本编号。查表（Embedding）就像翻字典，高冲突反向累加（coll）则解决“多个位置同时改同一词条”时的速度与可复现难题。',
      'EnCodec や DAC のような音声コーデックは音を離散トークンに変換します。高速な辞書参照と、同一項目への同時更新でも再現性を保つ勾配集約を測定します。',
    ),
    metricHint: words(
      'Watch high-collision backward rows (coll) and compare GB/s against memcpy ceiling.',
      '重点留意带 coll 标记的高冲突反向项，以及有效带宽占物理拷贝上限的比例。',
      '高競合の逆伝播（coll）と、memcpy 上限に対する GB/s の達成率が見どころです。',
    ),
    tags: {
      en: ['Embedding', 'IndexSelect', 'Gather', 'ScatterAdd'],
      zh: ['词表查表', '索引选择', '按轴采样', '确定性累加'],
      ja: ['Embedding', 'IndexSelect', 'Gather', 'ScatterAdd'],
    },
  },
  {
    id: 'precision-layout',
    index: '06',
    title: words('Precision & memory layouts', '精度转换与内存体检', '精度変換とメモリ配置'),
    tagline: words(
      'FP32/BF16/FP16 casts plus 56 pointwise ops across tricky layouts',
      '混合精度转换开销，以及 56 项基础运算在各类内存布局下的表现',
      '混合精度キャストと、多様なメモリ配置での 56 種の要素演算'),
    explain: words(
      'Real audio pipelines constantly slice, transpose, broadcast, and cast tensors between FP32, BF16, and FP16. The 56-case heatmap reveals where dispatch overhead or non-contiguous memory hurts.',
      '真实音频流程会频繁做精度转换、切片、转置和广播。这里的 56 项基础算子热力图把“小张量启动慢”还是“不连续内存读写慢”摊开在一张图里。',
      '音声処理では精度変換・転置・ブロードキャストが頻発します。56 ケースのヒートマップで、起動遅延や非連続メモリ配置の得手不得手を一望できます。',
    ),
    metricHint: words(
      'Use the heatmap to spot layout patterns instead of reading 56 rows one by one.',
      '直接看“算子 × 内存布局”热力矩阵找规律，不用一行行硬读 56 个名字。',
      '56 行を順に読む代わりに、演算×配置のヒートマップで傾向を掴めます。',
    ),
    tags: {
      en: ['Cast F32/BF16/FP16', 'Pointwise ×56', 'Transpose', 'Broadcast / Overlap'],
      zh: ['显式精度转换', '56 项基础算子', '转置 / 跨步', '广播 / 重叠'],
      ja: ['精度変換', '要素演算 ×56', '転置 / ストライド', 'ブロードキャスト'],
    },
  },
];

export const CAPABILITY_MAP: Record<CapabilityId, CapabilityMeta> = Object.fromEntries(
  CAPABILITIES.map(c => [c.id, c]),
) as Record<CapabilityId, CapabilityMeta>;

export interface HardwareGroup {
  key: string;
  label: string;
  kind: 'gpu' | 'cpu';
  vendor: string;
}

export function getHardwareGroup(device: string): HardwareGroup {
  const low = device.toLowerCase();
  if (low.includes('4090')) return { key: 'rtx4090', label: 'RTX 4090', kind: 'gpu', vendor: 'NVIDIA' };
  if (low.includes('3090')) return { key: 'rtx3090', label: 'RTX 3090', kind: 'gpu', vendor: 'NVIDIA' };
  if (low.includes('t4')) return { key: 't4', label: 'Tesla T4', kind: 'gpu', vendor: 'NVIDIA' };
  if (low.includes('l4')) return { key: 'l4', label: 'NVIDIA L4', kind: 'gpu', vendor: 'NVIDIA' };
  if (low.includes('epyc')) return { key: 'epyc', label: 'AMD EPYC 7B12', kind: 'cpu', vendor: 'AMD' };
  if (low.includes('xeon')) return { key: 'xeon', label: 'Intel Xeon', kind: 'cpu', vendor: 'Intel' };
  if (low.includes('i5')) return { key: 'i5', label: 'Core i5-13420H', kind: 'cpu', vendor: 'Intel' };
  return { key: low.replace(/[^a-z0-9]+/g, '-'), label: device, kind: 'cpu', vendor: '' };
}

export function classifyCase(receiptId: string, caseName: string, kind: string): CapabilityId {
  const n = caseName.toLowerCase();
  if (receiptId.startsWith('pointwise-v2-') || n.startsWith('cast_')) return 'precision-layout';
  if (
    n.startsWith('e2e_') ||
    n.includes('transformer') ||
    n.includes('typedtape') ||
    n.includes('tape_step') ||
    n.includes('tape_captured') ||
    n.includes('_adamw_step') ||
    n.includes('step-adamw') ||
    n.startsWith('spectrum-') ||
    n.startsWith('wave-') ||
    /^bf16_(mlp|swiglu|conv1d|transformer)$/.test(n) ||
    /^f16_(mlp|swiglu|conv1d|transformer)$/.test(n)
  ) {
    return 'training';
  }
  if (n.startsWith('conv') || n.startsWith('complex_')) return 'audio-dsp';
  if (n.startsWith('embed_') || n.startsWith('index_select_') || n.startsWith('gather_') || n.startsWith('scatter_add_')) {
    return 'indexing';
  }
  if (n.includes('gemm') || n.includes('gemv') || n.includes('bmm') || n.includes('linear')) return 'matmul';
  if (
    kind === 'sdpa' ||
    n.includes('sdpa') ||
    n.startsWith('mha_') ||
    n.startsWith('gqa_') ||
    n.includes('rmsnorm') ||
    n.includes('layernorm') ||
    n.includes('softmax') ||
    n.includes('rope') ||
    n.includes('cross-entropy') ||
    n.includes('swiglu')
  ) {
    return 'attention';
  }
  return kind === 'training' ? 'training' : 'precision-layout';
}

export function getStrongestComparison(comparisons: ComparisonEntry[]): ComparisonEntry {
  const sorted = [...comparisons].sort((a, b) => {
    if (a.otherUs !== b.otherUs) return a.otherUs - b.otherUs;
    return Number(Boolean(a.isSyntheticBest)) - Number(Boolean(b.isSyntheticBest));
  });
  return sorted[0];
}

export interface CaseDescription {
  title: string;
  phase: Record<Lang, string>;
  params: string[];
  note: string;
}

const OP_LABELS: Record<string, Record<Lang, string>> = {
  neg: words('Negate', '取反', '符号反転'),
  abs: words('Abs', '绝对值', '絶対値'),
  square: words('Square', '平方', '二乗'),
  reciprocal: words('Reciprocal', '倒数', '逆数'),
  sqrt: words('Sqrt', '平方根', '平方根'),
  exp: words('Exp', '指数 exp', '指数 exp'),
  log: words('Log', '对数 log', '対数 log'),
  relu: words('ReLU', 'ReLU 激活', 'ReLU'),
  sigmoid: words('Sigmoid', 'Sigmoid 激活', 'Sigmoid'),
  tanh: words('Tanh', 'Tanh 激活', 'Tanh'),
  silu: words('SiLU', 'SiLU 激活', 'SiLU'),
  softplus: words('Softplus', 'Softplus 激活', 'Softplus'),
  add: words('Add', '加法', '加算'),
  sub: words('Sub', '减法', '減算'),
  mul: words('Mul', '乘法', '乗算'),
  div: words('Div', '除法', '除算'),
};

export function describeCase(name: string, kind: string, lang: Lang): CaseDescription {
  const n = name;
  const pick = (en: string, zh: string, ja: string) => words(en, zh, ja)[lang];
  const params: string[] = [];

  const pushDim = (re: RegExp, fmt: (m: RegExpMatchArray) => string) => {
    const m = n.match(re);
    if (m) params.push(fmt(m));
  };

  const DTYPE_LABELS: Record<string, string> = {
    bf16: 'BF16',
    fp16: 'FP16',
    f16: 'FP16',
    f32: 'FP32',
    fp32: 'FP32',
  };

  pushDim(/(?:^|[-_])t(\d+)(?:[-_]|$)/i, m => `T=${m[1]}`);
  pushDim(/(?:^|[-_])d(\d+)(?:[-_]|$)/i, m => `D=${m[1]}`);
  pushDim(/(?:^|[-_])v(\d+)(?:[-_]|$)/i, m => `${pick('Vocab', '码本', '辞書')} ${m[1]}`);
  pushDim(/(?:^|[-_])n(\d{4,})(?:[-_]|$)/i, m => `N=${Number(m[1]).toLocaleString('en-US')}`);
  pushDim(/(?:^|[-_])(bf16|fp16|f16|f32|fp32)(?:[-_]|$)/i, m => DTYPE_LABELS[m[1].toLowerCase()] ?? m[1].toUpperCase());
  if (/causal/i.test(n)) params.push(pick('Causal', '因果', '因果'));
  if (/\bfull\b/i.test(n)) params.push(pick('Full mask', '全注意力', '全注意'));
  if (/\bgqa\b/i.test(n)) params.push('GQA');
  if (/\bcoll\b/i.test(n)) params.push(pick('High collision', '高冲突累加', '高競合'));
  if (/\b(nlc|ncl|nhwc|nchw)\b/i.test(n)) params.push(n.match(/\b(nlc|ncl|nhwc|nchw)\b/i)![1].toUpperCase());
  if (/silu_bias/i.test(n)) params.push('Bias + SiLU');
  else if (/gelu_bias/i.test(n)) params.push('Bias + GELU');

  let phase = words('Operator', '单算子', '演算');
  if (n.includes('fwd-bwd') || n.includes('fwd_bwd')) phase = words('Fwd + Bwd', '前向+反向', '順+逆伝播');
  else if (n.includes('bwd')) phase = words('Backward', '反向梯度', '逆伝播');
  else if (n.includes('infer') || n.includes('· inference')) phase = words('Inference', '推理', '推論');
  else if (n.includes('training') || n.includes('train') || kind === 'training') phase = words('Training step', '训练步', '学習ステップ');
  else if (n.includes('fwd')) phase = words('Forward', '前向推理', '順伝播');

  const exact: Record<string, { title: Record<Lang, string>; note: Record<Lang, string> }> = {
    'bf16-audio-transformer-6layer-adamw': {
      title: words('6-layer Audio Transformer (AdamW)', '6 层音频 Transformer 完整训练', '6 層音声 Transformer 学習'),
      note: words('Full multi-layer audio model step with BF16 forward, backward, and AdamW update.', '包含 6 层注意力与前馈网络的完整 BF16 训练步（含 AdamW 更新）。', '6 層のアテンションと FFN に AdamW 更新を加えた BF16 学習 1 ステップ。'),
    },
    'bf16_transformer': {
      title: words('Audio Transformer block (BF16)', 'Transformer 块训练（BF16）', 'Transformer ブロック（BF16）'),
      note: words('Captured training step combining attention, FFN, norms, and updates.', '融合注意力、前馈、归一化与参数更新的捕获训练步。', '注意・FFN・正規化・更新を一体で記録した学習ステップ。'),
    },
    'f16_transformer': {
      title: words('Audio Transformer block (FP16)', 'Transformer 块训练（FP16）', 'Transformer ブロック（FP16）'),
      note: words('Half-precision captured training step with dynamic scaling-safe path.', 'FP16 半精度捕获训练步，兼顾 Turing/Ada 显卡加速。', 'FP16 半精度で記録した学習ステップ。'),
    },
    'bf16_mlp': {
      title: words('MLP block (BF16)', 'MLP 多层感知机训练（BF16）', 'MLP ブロック（BF16）'),
      note: words('Dense linear + activation training step captured into a replayable graph.', '稠密全连接与激活的整步训练，测算图捕获与核融合收益。', '全結合＋活性化をグラフ記録した学習ステップ。'),
    },
    'f16_mlp': {
      title: words('MLP block (FP16)', 'MLP 多层感知机训练（FP16）', 'MLP ブロック（FP16）'),
      note: words('Half-precision MLP captured training step.', 'FP16 半精度 MLP 整步训练。', 'FP16 半精度の MLP 学習ステップ。'),
    },
    'bf16_swiglu': {
      title: words('SwiGLU FFN block (BF16)', 'SwiGLU 门控前馈训练（BF16）', 'SwiGLU FFN（BF16）'),
      note: words('Modern Transformer gated MLP step with fused activation gradients.', '现代大模型常用的门控前馈层整步训练。', '近年の Transformer で標準的なゲート付き FFN の学習ステップ。'),
    },
    'f16_swiglu': {
      title: words('SwiGLU FFN block (FP16)', 'SwiGLU 门控前馈训练（FP16）', 'SwiGLU FFN（FP16）'),
      note: words('FP16 gated MLP training step.', 'FP16 半精度门控前馈层整步训练。', 'FP16 のゲート付き FFN 学習ステップ。'),
    },
    'bf16_conv1d': {
      title: words('1D waveform Conv block (BF16)', '1D 波形卷积训练（BF16）', '1D 波形畳み込み（BF16）'),
      note: words('Audio time-domain convolution training step with cuDNN Tensor Cores.', '音频时域卷积整步训练，结合 cuDNN Tensor Core。', 'cuDNN Tensor Core を活用した 1D 波形畳み込み学習。'),
    },
    'f16_conv1d': {
      title: words('1D waveform Conv block (FP16)', '1D 波形卷积训练（FP16）', '1D 波形畳み込み（FP16）'),
      note: words('Half-precision audio Conv1d training step.', 'FP16 半精度音频一维卷积整步训练。', 'FP16 の 1D 音声畳み込み学習。'),
    },
    'bf16_mlp_adamw_step': {
      title: words('CPU MLP + AdamW step (BF16)', 'CPU 端 MLP + AdamW 训练步', 'CPU MLP + AdamW 学習'),
      note: words('BF16 forward/backward paired with master-weight AdamW update on Xeon AVX2.', '在 Xeon AVX2 上测量的 BF16 前反向 + FP32 主权重 AdamW 更新。', 'Xeon AVX2 上での BF16 順逆伝播とマスター重み AdamW 更新。'),
    },
    'bf16_rmsnorm_fwd_bwd': {
      title: words('CPU RMSNorm (Fwd + Bwd, BF16)', 'CPU 端 RMSNorm 前反向（BF16）', 'CPU RMSNorm 順+逆（BF16）'),
      note: words('Root-mean-square layer normalization executed directly in BF16 on AVX2.', '现代模型常用的均方根归一化，测试 CPU 直接处理 BF16 的速度。', 'AVX2 上で BF16 を直接処理する RMS 正規化。'),
    },
    'audio-transformer-step-adamw': {
      title: words('CPU Audio Transformer (FP32 AdamW)', 'CPU 音频 Transformer 严格 FP32 训练', 'CPU 音声 Transformer（FP32）'),
      note: words('Single-threaded strict-FP32 Transformer training step with fused AdamW.', '单线程严格 FP32 完整训练步，验证无降精度前提下的 CPU 表现。', 'シングルスレッド厳密 FP32 での Transformer 学習ステップ。'),
    },
    'spectral-vocoder-step-adamw': {
      title: words('CPU Spectral Vocoder (FP32 AdamW)', 'CPU 频谱声码器严格 FP32 训练', 'CPU スペクトルボコーダ（FP32）'),
      note: words('Complete vocoder training step combining spectral transforms and AdamW.', '结合频谱处理与 AdamW 的声码器整步训练。', 'スペクトル変換と AdamW を組み合わせたボコーダ学習。'),
    },
    'complex_tape_spec_step': {
      title: words('Complex spectral training step', '复数频谱端到端训练步', '複素スペクトル学習ステップ'),
      note: words('Tape-recorded complex64 spectral filtering forward, backward, and update.', '模拟频域降噪/滤波网络的复数前向、反向与参数更新整步。', '周波数フィルタ網の複素順伝播・逆伝播・更新の 1 ステップ。'),
    },
    'complex_bcast_mul_fwd_spec': {
      title: words('Complex filter mask (Forward)', '复数频谱掩码乘（前向）', '複素スペクトルマスク（順）'),
      note: words('Broadcast multiplication applying a learnable frequency filter to a spectrogram.', '把可学习的频域滤波器广播乘到整段频谱图上。', '学習可能な周波数フィルタをスペクトログラムに適用する演算。'),
    },
    'complex_bcast_mul_bwd_filter': {
      title: words('Complex filter mask (Backward)', '复数频谱掩码乘（反向求导）', '複素スペクトルマスク（逆）'),
      note: words('Reduces spectral gradients back onto the shared frequency filter.', '将整段频谱梯度归约回共享的频域滤波器参数。', 'スペクトル勾配を共有フィルタパラメータへ集約する逆伝播。'),
    },
    'bmm-linear': {
      title: words('Batched linear matmul (FP32)', '批量线性矩阵乘（FP32）', 'バッチ線形行列積（FP32）'),
      note: words('Strict-FP32 batched matrix multiplication for multi-head or batched audio layers.', '用于多头或批量音频层的严格 FP32 矩阵乘。', 'マルチヘッド・バッチ音声層向けの厳密 FP32 行列積。'),
    },
    'norm-layernorm-256': {
      title: words('LayerNorm (D=256, FP32)', 'LayerNorm 层归一化（D=256）', 'LayerNorm（D=256, FP32）'),
      note: words('Stabilizes feature distributions across each frame of audio.', '在每一帧音频特征上做均值方差归一化，让训练更稳定。', '各フレームの特徴分布を整えて学習を安定化します。'),
    },
    'norm-rmsnorm-512': {
      title: words('RMSNorm (D=512, FP32)', 'RMSNorm 归一化（D=512）', 'RMSNorm（D=512, FP32）'),
      note: words('Lighter mean-free normalization favored by modern Transformers.', '省去均值计算的轻量化归一化，广泛用于现代音频大模型。', '平均引きを省いた軽量な正規化。'),
    },
    'softmax-256': {
      title: words('Softmax (D=256, FP32)', 'Softmax 概率归一化（D=256）', 'Softmax（D=256, FP32）'),
      note: words('Turns raw attention scores into normalized weights with numerical safety.', '把注意力打分转为概率分布，同时防范指数溢出。', 'スコアを数値安定な確率分布へ変換します。'),
    },
    'sdpa-causal-t128-d64': {
      title: words('CPU Causal Flash SDPA (T=128)', 'CPU 因果 Flash 注意力（T=128）', 'CPU 因果 Flash SDPA（T=128）'),
      note: words('Cache-tiled online-softmax attention running strictly in FP32 on CPU.', '单线程 AVX2 分块注意力，严格 FP32 且低内存占用。', 'CPU 上で L1 タイル化した厳密 FP32 アテンション。'),
    },
    'spectrum-medium': {
      title: words('Spectral training · Medium (FP32)', '频谱训练步 · 中等规模', 'スペクトル学習・中規模'),
      note: words('Medium spectrogram forward, backward, and SGD update step.', '中等尺寸频谱图的前反向与更新整步。', '中規模スペクトログラムの学習ステップ。'),
    },
    'spectrum-large': {
      title: words('Spectral training · Large (FP32)', '频谱训练步 · 大规模', 'スペクトル学習・大規模'),
      note: words('Large spectrogram step stressing CPU SIMD and memory bandwidth.', '大尺寸频谱训练步，重点考验 SIMD 向量化与缓存复用。', '大規模スペクトルの学習ステップ。SIMD と帯域が鍵です。'),
    },
    'wave-multichannel': {
      title: words('Waveform training · Multichannel', '多声道波形训练步（FP32）', '多チャンネル波形学習'),
      note: words('Multi-channel time-domain waveform update step.', '多通道音频波形的整步训练。', 'マルチチャンネル波形の学習ステップ。'),
    },
    'wave-long': {
      title: words('Waveform training · Long clip', '长音频波形训练步（FP32）', '長尺波形学習'),
      note: words('Longer audio segment training step stressing loop fusion.', '较长音频片段的整步训练，考验循环融合与访存效率。', '長尺クリップの学習ステップ。'),
    },
    'rvq_ste_tape_step_b32_t128_d128_v1024_bf16': {
      title: words('RVQ codec STE training step', 'RVQ 音频码本直通估计训练步', 'RVQ コーデック STE 学習'),
      note: words('Full residual vector quantization step with straight-through estimator gradients.', '神经音频编解码器核心训练环节：码本量化 + 直通梯度回传 + 更新。', '音声コーデックの核となる残差ベクトル量子化（RVQ）＋勾配通過の学習。'),
    },
  };

  if (exact[n]) {
    return { title: exact[n].title[lang], phase, params, note: exact[n].note[lang] };
  }

  // Pattern-based decoders for clean human-readable names across suites
  if (n.startsWith('ffn_')) {
    const label = n.includes('tc_typed')
      ? pick('FFN Tensor Core training step', 'FFN Tensor Core 混合精度训练步', 'FFN Tensor Core 学習')
      : n.includes('bf16_typed')
        ? pick('FFN BF16 typed-tape step', 'FFN BF16 混合精度训练步', 'FFN BF16 学習ステップ')
        : pick('FFN FP32 tape step', 'FFN FP32 基准训练步', 'FFN FP32 学習ステップ');
    const shape = n.match(/ffn_(\d+x\d+x\d+)/)?.[1];
    if (shape) params.unshift(shape);
    return {
      title: label,
      phase,
      params,
      note: pick(
        'Two-layer feed-forward network step comparing explicit casts, Tensor Core cuBLASLt, and captured replay.',
        '两层前馈网络的完整训练步，直观对比 FP32 基准、显式混合精度与 Tensor Core 的提速。',
        '2 層 FFN の学習ステップ。FP32・混合精度・Tensor Core の差を測ります。',
      ),
    };
  }

  if (n.startsWith('cast_')) {
    const m = n.match(/cast_(f32|bf16|f16)_to_(f32|bf16|f16)_(\d+m)/);
    if (m) {
      const src = m[1].toUpperCase().replace('F', 'FP');
      const dst = m[2].toUpperCase().replace('F', 'FP');
      params.push(`${m[3].toUpperCase()} ${pick('elements', '元素', '要素')}`);
      return {
        title: `${pick('Cast', '精度转换', 'キャスト')} ${src.replace('BFP', 'BF')} → ${dst.replace('BFP', 'BF')}`,
        phase: words('Memory cast', '精度转换', '精度変換'),
        params,
        note: pick(
          'Explicit rounding-to-nearest-even conversion—fast casts keep mixed-precision pipelines from stalling.',
          '显式无损规则精度转换（RNE），避免混合精度训练在转换处卡成瓶颈。',
          '明示的な丸め変換。混合精度パイプラインの転送ボトルネックを防ぎます。',
        ),
      };
    }
  }

  if (n.startsWith('gemv_') || n.startsWith('f16_gemv_')) {
    const mBatch = n.match(/m(\d+)/i)?.[1] ?? '1';
    const shape = n.match(/(\d+x\d+)/)?.[1];
    if (shape) params.unshift(`M=${mBatch} · ${shape}`);
    else params.unshift(`M=${mBatch}`);
    return {
      title: pick(
        `Streaming GEMV (M=${mBatch}${n.includes('silu') ? ' + SiLU' : n.includes('gelu') ? ' + GELU' : ''})`,
        `流式小批量矩阵向量乘（M=${mBatch}${n.includes('silu') ? ' · 融合 SiLU' : n.includes('gelu') ? ' · 融合 GELU' : ''}）`,
        `逐次 GEMV（M=${mBatch}${n.includes('silu') ? ' + SiLU' : n.includes('gelu') ? ' + GELU' : ''}）`,
      ),
      phase: words('Streaming decode', '流式解码', '逐次デコード'),
      params,
      note: pick(
        'Simulates frame-by-frame live generation where reading weights from VRAM dominates latency.',
        '模拟实时语音逐帧生成，计算量小但必须读完整块权重，直接考验显存带宽极限。',
        '実時間の逐次生成を模擬。重みのメモリ読み込み帯域が性能を決めます。',
      ),
    };
  }

  if (n.startsWith('gemm_')) {
    const mBatch = n.match(/m(\d+)/i)?.[1];
    const shape = n.match(/(\d+x\d+)/)?.[1];
    if (mBatch && shape) params.unshift(`M=${mBatch} · ${shape}`);
    return {
      title: pick(
        `Batch GEMM${n.includes('silu') ? ' + Bias/SiLU' : n.includes('gelu') ? ' + Bias/GELU' : ''}`,
        `大批量矩阵乘${n.includes('silu') ? '（融合 Bias+SiLU）' : n.includes('gelu') ? '（融合 Bias+GELU）' : ''}`,
        `バッチ GEMM${n.includes('silu') ? ' + Bias/SiLU' : n.includes('gelu') ? ' + Bias/GELU' : ''}`,
      ),
      phase: words('Tensor Core', '批量计算', '行列積'),
      params,
      note: pick(
        'Heavy matmul executed via cuBLASLt Tensor Cores; fused epilogues skip extra memory round-trips.',
        '调用 cuBLASLt Tensor Core 执行稠密矩阵乘；融合偏置与激活减少中间显存读写。',
        'cuBLASLt Tensor Core による行列積。後処理の融合でメモリ往復を省きます。',
      ),
    };
  }

  if (n.startsWith('bmm_')) {
    const shape = n.replace('bmm_', '');
    params.unshift(shape);
    return {
      title: pick('Batched Matmul (BMM)', '分批矩阵乘（BMM）', 'バッチ行列積（BMM）'),
      phase: words('Operator', '分批矩阵乘', '演算'),
      params,
      note: pick('Parallel attention-style matrix multiply across 16 heads/batches.', '多头注意力风格的并行分批矩阵乘。', 'マルチヘッド相当の並列バッチ行列積。'),
    };
  }

  if (n.startsWith('bf16-linear-')) {
    return {
      title: pick('BF16 Linear layer (Fwd + Bwd)', 'BF16 线性层（前向+反向）', 'BF16 線形層（順+逆）'),
      phase,
      params: ['2048×1024', 'BF16'],
      note: pick('Standard dense projection plus activation and weight gradients.', '神经网络最常用的全连接层前向与权重/输入反向梯度。', '全結合層の順伝播と勾配計算。'),
    };
  }

  if (n.startsWith('bf16-rmsnorm-')) {
    return {
      title: pick('BF16 RMSNorm (Fwd + Bwd)', 'BF16 RMSNorm 归一化（前向+反向）', 'BF16 RMSNorm（順+逆）'),
      phase,
      params: ['2048×1024', 'BF16'],
      note: pick('Memory-bound normalization across 2048 tokens.', '对 2048 个时间帧执行轻量化均方根归一化。', '2048 トークンに対する軽量な RMS 正規化。'),
    };
  }

  if (n.startsWith('bf16-swiglu-')) {
    return {
      title: pick('BF16 SwiGLU (Fwd + Bwd)', 'BF16 SwiGLU 门控激活（前向+反向）', 'BF16 SwiGLU（順+逆）'),
      phase,
      params: ['2048×1536', 'BF16'],
      note: pick('Fused gated activation frequently used inside modern audio Transformers.', '现代音频大模型 FFN 中高频出现的融合门控激活。', 'FFN で多用されるゲート付き活性化の融合演算。'),
    };
  }

  if (n.startsWith('bf16-rope-')) {
    return {
      title: pick('BF16 RoPE positional encoding', 'BF16 RoPE 旋转位置编码', 'BF16 RoPE 位置符号化'),
      phase,
      params,
      note: pick('Encodes relative timing order directly into attention queries and keys.', '把声音的相对时间先后关系直接旋转编码进注意力向量。', '相対的な時間順序をクエリ・キーに回転として埋め込みます。'),
    };
  }

  if (n.startsWith('bf16-cross-entropy-')) {
    return {
      title: pick('BF16 Cross-Entropy loss', 'BF16 交叉熵损失（前向+反向）', 'BF16 交差エントロピー損失'),
      phase,
      params: ['2048×4096', 'BF16'],
      note: pick('Measures token prediction error over a 4,096-token audio vocabulary.', '在 4,096 词表规模下衡量离散音频令牌的预测误差。', '4,096 語彙の音声トークン予測誤差を計算します。'),
    };
  }

  if (n.startsWith('e2e_packed_rope_sdpa_step_')) {
    params.push(pick('Packed cu_seqlens', '变长打包', '可変長パック'), pick('Dynamic metadata', '动态元数据', '動的メタデータ'));
    return {
      title: pick('Packed RoPE + SDPA training step', '变长打包 RoPE + 注意力整步训练', 'パック RoPE + SDPA 学習ステップ'),
      phase: words('Training step', '训练步', '学習ステップ'),
      params,
      note: pick(
        'Zero-recapture single CUDA Graph training step combining per-segment packed RoPE and block-sparse SDPA driven by a 64-byte StepControlBlock.',
        '由 64 字节 StepControlBlock 驱动动态分段长度与位置偏移，单次 CUDA Graph 零重捕获执行打包 RoPE 与块稀疏注意力完整训练步。',
        '64 バイトの StepControlBlock で動的 cu_seqlens と位置オフセットを渡し、再記録なしの単一 CUDA Graph で実行する学習ステップです。',
      ),
    };
  }

  if (n.startsWith('rope_')) {
    if (n.includes('halfsplit')) params.push('HalfSplit');
    if (n.includes('interleaved')) params.push('Interleaved');
    if (n.includes('yarn')) params.push('YaRN');
    if (n.includes('packed')) params.push(pick('Packed cu_seqlens', '变长打包分段重置', 'パック区間リセット'));
    return {
      title: n.includes('yarn')
        ? pick('RoPE · HalfSplit + YaRN scaling', 'RoPE 旋转位置编码（HalfSplit + YaRN 长上下文缩放）', 'RoPE（HalfSplit + YaRN スケーリング）')
        : pick('RoPE · Interleaved + Packed cu_seqlens', 'RoPE 旋转位置编码（交错布局 + 变长打包重置）', 'RoPE（インターリーブ + パック区間リセット）'),
      phase: words('Fwd + Bwd', '前向+反向', '順+逆伝播'),
      params,
      note: n.includes('yarn')
        ? pick(
          'Extends effective audio context length with YaRN frequency scaling in standard half-split RoPE layout.',
          '标准 HalfSplit 布局配合 YaRN 频率缩放，用于平滑外推超长音频序列上下文。',
          '標準 HalfSplit 配置に YaRN 周波数スケーリングを組み合わせ、長い音声系列へ拡張します。',
        )
        : pick(
          'Adjacent-pair interleaved RoPE resetting positions independently for each packed audio segment via cu_seqlens.',
          '相邻奇偶交错布局（Interleaved），按 cu_seqlens 为同一批次中打包的多条音频独立重置位置计数。',
          '隣接ペアのインターリーブ配置で、cu_seqlens に従いパック内の各音声クリップ先頭で位置をリセットします。',
        ),
    };
  }

  if (n.startsWith('sdpa_sliding_window_')) {
    params.push(pick('Sliding Window', '滑动窗口', 'スライディング窓'));
    return {
      title: pick('Masked SDPA · Sliding Window', '块稀疏注意力 · 滑动窗口（Sliding Window）', 'ブロック疎 SDPA · スライディング窓'),
      phase: words('Fwd + Bwd', '前向+反向', '順+逆伝播'),
      params,
      note: pick(
        'Block-skipping local window attention—skips out-of-window KV tiles to accelerate long-audio encoders.',
        '仅关注当前帧附近的局部窗口，跳过窗口外全部 KV 计算块，大幅降低长音频注意力开销。',
        '局所窓外の KV タイルを丸ごとスキップし、長い音声エンコーダを高速化します。',
      ),
    };
  }

  if (n.startsWith('sdpa_streaming_chunk_')) {
    params.push(pick('Streaming Chunk', '流式分块', 'ストリーミングチャンク'));
    return {
      title: pick('Masked SDPA · Streaming Chunk', '块稀疏注意力 · 流式分块（Streaming Chunk）', 'ブロック疎 SDPA · ストリーミングチャンク'),
      phase: words('Fwd + Bwd', '前向+反向', '順+逆伝播'),
      params,
      note: pick(
        'Chunk-causal attention with bounded left context built for low-latency live speech encoders.',
        '面向低延迟实时语音编码器的分块因果注意力，限定左侧历史窗口并跳过无效计算块。',
        '低遅延な実時間音声エンコーダ向けのチャンク因果アテンション。',
      ),
    };
  }

  if (n.startsWith('sdpa_packed_cu_seqlens_')) {
    params.push(pick('Packed cu_seqlens', '变长打包', '可変長パック'));
    return {
      title: pick('Packed SDPA · Variable-length cu_seqlens', '变长打包注意力（Packed cu_seqlens）', '可変長パック SDPA（cu_seqlens）'),
      phase: words('Fwd + Bwd', '前向+反向', '順+逆伝播'),
      params,
      note: pick(
        'Packs variable-length audio clips end-to-end with zero padding waste and strict cross-clip isolation.',
        '把多条长短不一的音频无缝拼成一条序列，零填充浪费且不同音频片段间严格隔离。',
        '長さの異なる複数音声をパディングなしで詰め、クリップ間を厳密に遮断して計算します。',
      ),
    };
  }

  if (n.startsWith('sdpa_packed_padded_dense_baseline_')) {
    params.push(pick('Dense Padded Baseline', '稠密填充对照', '密パディング対照'));
    return {
      title: pick('SDPA · Dense Padded Baseline (vs Packed)', '注意力 · 稠密填充对照基线', 'SDPA · パディング密計算ベースライン'),
      phase: words('Fwd + Bwd', '前向+反向', '順+逆伝播'),
      params,
      note: pick(
        'Control workload measuring the real end-to-end speedup of sequence packing over traditional zero-padded dense batches.',
        '对照基线：用来直观衡量变长打包相比传统“补零对齐后稠密计算”的真实收益。',
        '従来のゼロパディング付き密計算に対する、シーケンスパッキングの実効加速を示す対照負荷です。',
      ),
    };
  }

  if (n.startsWith('sdpa_bool_mask_')) {
    params.push(pick('Bool Mask', '布尔掩码', 'ブールマスク'));
    return {
      title: pick('Masked SDPA · Arbitrary Bool Mask', '任意布尔掩码注意力（Bool Mask）', '任意ブールマスク SDPA'),
      phase: words('Fwd + Bwd', '前向+反向', '順+逆伝播'),
      params,
      note: pick(
        'Arbitrary 2D/4D boolean mask with bit-packed tile skipping and exact 0.0 output (zero NaNs) on fully masked rows.',
        '支持任意 2D/4D 布尔掩码，通过位压缩跳过全空块，全屏蔽行严格输出 0 且零 NaN。',
        '任意の 2D/4D ブールマスクに対応し、ビット圧縮タイルスキップで全遮断行も NaN なく 0 を出力します。',
      ),
    };
  }

  if (n.startsWith('sdpa_additive_bias_')) {
    params.push(pick('Additive Bias', '加性偏置', '加算バイアス'), pick('dBias grad', '偏置梯度', 'dBias 勾配'));
    return {
      title: pick('Masked SDPA · Differentiable Additive Bias', '可微加性偏置注意力（Additive Bias）', '微分可能な加算バイアス SDPA'),
      phase: words('Fwd + Bwd', '前向+反向', '順+逆伝播'),
      params,
      note: pick(
        'Supports arbitrary float attention bias (such as ALiBi or relative bias) with fused broadcast dBias backward reduction.',
        '支持任意浮点注意力偏置（如 ALiBi / 相对位置偏置），并在反向传播中融合计算广播 dBias 梯度。',
        'ALiBi や相対位置バイアスなどの任意加算バイアスと、ブロードキャスト dBias 勾配の融合逆伝播に対応します。',
      ),
    };
  }

  if (n.includes('sdpa') || n.startsWith('mha_') || n.startsWith('gqa_')) {
    const isGqa = n.includes('gqa');
    const isTape = n.includes('TypedTape');
    return {
      title: isTape
        ? pick('GQA FlashAttention-2 (TypedTape)', 'GQA 注意力 · 整段 Tape 训练步', 'GQA FlashAttention-2（Tape）')
        : `${isGqa ? 'GQA' : 'MHA'} FlashAttention-2`,
      phase,
      params,
      note: pick(
        'Memory-efficient fused attention using online softmax—avoids allocating huge T×T score matrices.',
        '使用分块在线 Softmax 的融合注意力，避免生成巨大的 T×T 显存矩阵，支持更长音频上下文。',
        'オンライン Softmax による省メモリ融合アテンション。長い音声系列を扱えます。',
      ),
    };
  }

  if (n.startsWith('conv')) {
    const isT = n.startsWith('convt');
    const is2d = n.includes('2d');
    const arch = n.includes('dac') ? 'DAC' : n.includes('unet') ? 'UNet' : '';
    const extra = n.includes('dilated')
      ? pick(' · Dilated', ' · 空洞卷积', '・拡張')
      : n.includes('dec')
        ? pick(' · Decoder', ' · 解码器上采样', '・デコーダ')
        : n.includes('enc')
          ? pick(' · Encoder', ' · 编码器下采样', '・エンコーダ')
          : '';
    return {
      title: `${arch ? arch + ' ' : ''}${isT ? (is2d ? pick('ConvTranspose2d', '二维转置卷积', '2D 転置畳み込み') : pick('ConvTranspose1d', '一维转置卷积', '1D 転置畳み込み')) : (is2d ? pick('Conv2d', '二维频谱卷积', '2D 畳み込み') : pick('Conv1d', '一维波形卷积', '1D 畳み込み'))}${extra}`,
      phase,
      params,
      note: isT
        ? pick('Upsamples latent audio frames back into playable waveforms or spectrograms.', '把压缩特征上采样还原为可听波形或高分辨率频谱。', '圧縮特徴を波形やスペクトログラムへ拡大復元します。')
        : is2d
          ? pick('Processes time-frequency spectrograms for denoising and source separation.', '在时频谱图上提取局部纹理，常见于降噪与人声分离 UNet。', 'スペクトログラム上で特徴を抽出します（ノイズ除去等）。')
          : pick('Extracts local acoustic patterns directly from raw waveforms.', '直接从连续音频波形中提取局部声学特征。', '時間波形から局所的な音響特徴を直接抽出します。'),
    };
  }

  if (n.startsWith('complex_')) {
    const op = n.includes('conj')
      ? pick('Conjugate', '共轭', '共役')
      : n.includes('add')
        ? pick('Addition', '加法', '加算')
        : n.includes('mul')
          ? pick('Multiply', '乘法', '乗算')
          : pick('Magnitude |z|', '幅度 |z|', '振幅 |z|');
    const size = n.includes('8m') ? '8M' : n.includes('2m') ? '2M' : '';
    if (size) params.unshift(`${size} ${pick('complex', '复数点', '複素数')}`);
    return {
      title: `${pick('Complex64', 'Complex64 复数', 'Complex64')} ${op}`,
      phase,
      params,
      note: pick(
        'Interleaved real+imaginary spectral math preserving both volume and phase.',
        '交错存储实部与虚部的频谱运算，同时保真音量与相位信息。',
        '実部・虚部を組にしたスペクトル演算。音量と位相を保ちます。',
      ),
    };
  }

  if (n.startsWith('embed_')) {
    const isBwd = n.includes('_bwd_');
    return {
      title: isBwd
        ? pick('Embedding gradient update', 'Embedding 码本反向累加', 'Embedding 勾配集約')
        : pick('Embedding codebook lookup', 'Embedding 码本查表', 'Embedding 辞書参照'),
      phase,
      params,
      note: isBwd
        ? n.includes('coll')
          ? pick('Many tokens update the same small codebook entries—tests deterministic conflict resolution.', '8192 个令牌高频撞向仅 1024 条小码本，考验无竞态并行累加。', '小さな辞書に多数の更新が集中する高競合テスト。')
          : pick('Routes gradients back to active dictionary entries cleanly and deterministically.', '把反向梯度安全、可复现地汇总回命中的词表行。', '参照された辞書行へ決定的に勾配を集約します。')
        : pick('Gathers vector representations from a discrete audio or token table.', '按离散编号批量取出对应特征向量，类似高速翻字典。', 'トークン番号に対応するベクトルを辞書から取り出します。'),
    };
  }

  if (n.startsWith('index_select_')) {
    return {
      title: n.includes('bwd')
        ? pick('IndexSelect backward', '按索引切片（反向）', 'IndexSelect 逆伝播')
        : pick('IndexSelect forward', '按索引切片（前向）', 'IndexSelect 順伝播'),
      phase,
      params,
      note: pick('Selects arbitrary rows/frames along a tensor axis.', '沿着指定维度按索引挑出子帧或子通道。', '指定軸から任意の行やフレームを抽出します。'),
    };
  }

  if (n.startsWith('gather_')) {
    return {
      title: pick('Gather along axis', 'Gather 按索引采集', 'Gather 収集'),
      phase,
      params,
      note: pick('Picks dynamic elements from each slice according to an index map.', '按索引表从每个切片里动态抽取目标元素。', 'インデックス表に従って各要素を動的に取得します。'),
    };
  }

  if (n.startsWith('scatter_add_')) {
    const isColl = n.includes('coll');
    return {
      title: isColl
        ? pick('ScatterAdd (1D high collision)', 'ScatterAdd 高冲突累加（1D）', 'ScatterAdd 高競合（1D）')
        : pick('ScatterAdd (Fiber / vector)', 'ScatterAdd 向量累加', 'ScatterAdd ベクトル加算'),
      phase,
      params,
      note: isColl
        ? pick('65,536 updates funnel into 1,024 bins with deterministic FP32 ordering.', '65,536 条更新汇入 1,024 个桶，要求高速且结果位级可复现。', '65,536 件の更新を 1,024 バケットへ決定的に加算。')
        : pick('Accumulates vector fibers into indexed slots without race conditions.', '把整条特征向量安全累加到目标索引槽位。', '特徴ベクトルを指定位置へ競合なく集約します。'),
    };
  }

  // Fallback for pointwise ops if ever rendered in table mode
  const pw = n.match(/^(tiny|bulk|channel|outer|transpose-read|transpose-write|gapped|overlap|scalar-left|scalar-right)-(.+)$/);
  if (pw) {
    const opLabel = OP_LABELS[pw[2]]?.[lang] ?? pw[2];
    const layoutNames: Record<string, Record<Lang, string>> = {
      tiny: words('Tiny tensor', '小张量（测调度）', '極小テンソル'),
      bulk: words('Bulk contiguous', '大连续张量（测带宽）', '大連続テンソル'),
      channel: words('Channel broadcast', '通道广播', 'チャンネル放送'),
      outer: words('Outer broadcast', '外积广播', '外側ブロードキャスト'),
      'transpose-read': words('Transposed read', '转置读取', '転置読み取り'),
      'transpose-write': words('Transposed write', '转置写入', '転置書き込み'),
      gapped: words('Gapped stride', '跨步间隔', '間隔ストライド'),
      overlap: words('Overlapping memory', '内存重叠', 'メモリ重複'),
      'scalar-left': words('Scalar on left', '标量在左', '左スカラー'),
      'scalar-right': words('Scalar on right', '标量在右', '右スカラー'),
    };
    return {
      title: `${opLabel} · ${layoutNames[pw[1]]?.[lang] ?? pw[1]}`,
      phase: words('Pointwise', '逐元素', '要素演算'),
      params: ['FP32'],
      note: pick('Part of the 56-case FP32 operator and memory-layout characterization matrix.', '属于 56 项 FP32 逐元素算子与内存布局体检矩阵。', '56 ケースの FP32 要素演算・配置特性マトリクスの一部です。'),
    };
  }

  return { title: name, phase, params, note: '' };
}

export function formatUs(us: number): string {
  if (us >= 1000) return `${(us / 1000).toFixed(us >= 10000 ? 1 : 2)} ms`;
  if (us >= 100) return `${us.toFixed(1)} µs`;
  return `${us.toFixed(2)} µs`;
}

export function formatBytes(bytes: number): string {
  if (bytes === 0) return '0 B';
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024 ** 3)).toFixed(2)} GB`;
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 ** 2)).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${Math.round(bytes)} B`;
}

export function geomean(values: number[]): number {
  const positive = values.filter(v => Number.isFinite(v) && v > 0);
  if (positive.length === 0) return 1;
  return Math.exp(positive.reduce((sum, v) => sum + Math.log(v), 0) / positive.length);
}
