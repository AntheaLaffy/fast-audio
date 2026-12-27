import { words, type Words } from './i18n';

export interface CodeExample {
  id: string;
  filename: string;
  title: Words;
  description: Words;
  symbols: string[];
  code: string;
}

export const CODE_EXAMPLES: CodeExample[] = [
  {
    id: 'first-tensor',
    filename: 'main.rs',
    title: words("Matrix multiplication", "张量乘法", "テンソルの行列積"),
    description: words("Multiply two tensors on the portable CPU backend and check both output values.", "用通用 CPU 后端完成两个张量的矩阵乘法，并检查两个输出值。", "標準 CPU バックエンドで二つのテンソルを掛け、出力の二つの値を確認します。"),
    symbols: ["Tensor", "cpu::Cpu", "Tensor::from_vec", "Tensor::zeros", "cpu::Cpu::matmul"],
    code: `use fast_audio::{Tensor, cpu::Cpu};

fn main() -> Result<(), fast_audio::Error> {
    let cpu = Cpu::Reference; // Portable CPU backend
    let a = Tensor::from_vec([2, 3], vec![1., 2., 3., 4., 5., 6.])?;
    let b = Tensor::from_vec([3, 1], vec![1., 0., -1.])?;
    let mut output = Tensor::zeros([2, 1])?;
    cpu.matmul(&a, &b, &mut output)?;
    assert_eq!(output.data(), &[-2., -2.]);
    Ok(())
}`,
  },
  {
    id: 'fusion-tape',
    filename: 'training_step.rs',
    title: words("Training tape", "训练执行带", "学習テープ"),
    description: words("Build a waveform training graph and reuse its CPU tape for a hundred SGD steps.", "构建波形训练图，复用 CPU 执行带完成一百步 SGD 更新。", "波形の学習グラフを構築し、CPU テープを再利用して SGD を 100 ステップ実行します。"),
    symbols: ["autograd::Builder", "autograd::Binding", "cpu::Tape", "Shared", "cpu::Tape::step_scalar"],
    code: `use fast_audio::{
    BinaryOp, ReduceOp, Result, Shared, Tensor, UnaryOp,
    autograd::{Binding, Builder},
    cpu::{self, Cpu},
};

pub fn train_waveform_block() -> Result<()> {
    // 1. Declare a checked, fixed-shape reverse-mode DAG
    let mut b = Builder::new()?;
    let x      = b.leaf([4, 1024], false)?;
    let gain   = b.leaf([4, 1], true)?;
    let bias   = b.leaf([4, 1], true)?;
    let target = b.leaf([4, 1024], false)?;

    let scaled = b.binary(BinaryOp::Mul, x, gain)?;
    let shifted = b.binary(BinaryOp::Add, scaled, bias)?;
    let pred   = b.unary(UnaryOp::Tanh, shifted)?;
    let diff   = b.binary(BinaryOp::Sub, pred, target)?;
    let sq     = b.unary(UnaryOp::Square, diff)?;
    let loss   = b.reduce(ReduceOp::Mean, sq, &[0, 1], false)?;
    let program = b.finish(&[loss])?;

    // 2. Bind guarded Shared<Tensor> owners — prepare the reusable tape
    let cpu = Cpu::Reference;
    let g_own = Shared::new(Tensor::from_vec([4, 1], vec![1.; 4])?)?;
    let b_own = Shared::new(Tensor::zeros([4, 1])?)?;
    let mut tape = cpu::Tape::new(cpu, &program, &[
        Binding::new(x,      Shared::new(Tensor::zeros([4, 1024])?)?),
        Binding::new(gain,   g_own.clone()),
        Binding::new(bias,   b_own.clone()),
        Binding::new(target, Shared::new(Tensor::zeros([4, 1024])?)?),
    ])?;

    for _ in 0..100 {
        tape.step_scalar(&[gain, bias], 1e-2)?; // Forward, backward and SGD
    }
    Ok(())
}`,
  },
  {
    id: 'cuda-graph',
    filename: 'cuda_captured.rs',
    title: words("CUDA Graph replay", "CUDA Graph 重放", "CUDA Graph の再生"),
    description: words("Capture an SGD update on an NVIDIA GPU and replay the captured step.", "在 NVIDIA GPU 上捕获 SGD 更新，并重放该训练步骤。", "NVIDIA GPU で SGD 更新を記録し、その学習ステップを再生します。"),
    symbols: [],
    code: `use fast_audio::{
    Result, Shared, Tensor,
    autograd::{Binding, Program, Value},
    cuda::{self, Cuda},
};

pub fn run_captured_cuda_step(
    program: &Program,
    leaves: &[(Value, Tensor)],
    params: &[Value],
) -> Result<()> {
    // Owned single-session CUDA context with static 4 MiB cuBLAS workspace
    let gpu = Cuda::new(0)?;
    let mut bindings = Vec::with_capacity(leaves.len());
    for (val, host_tensor) in leaves {
        let dev = gpu.upload(host_tensor)?;
        bindings.push(Binding::new(*val, Shared::new(dev)?));
    }

    // NVRTC compiles strict-FP32 fused kernels (no --use_fast_math) into PTX cache
    let mut tape = cuda::Tape::new(&gpu, program, &bindings)?;

    // First call captures; subsequent calls validate pointers/generations & replay
    for _ in 0..1000 {
        tape.step_scalar_captured(params, 1e-2)?;
    }
    gpu.synchronize()?;
    Ok(())
}`,
  },
  {
    id: 'spectral-diff',
    filename: 'examples/spectral-train.rs',
    title: words("Differentiable STFT", "可微 STFT", "微分可能な STFT"),
    description: words("Construct a training graph that masks a spectrum and reconstructs its waveform.", "构建训练图，对频谱应用掩码后重建波形。", "スペクトルにマスクを掛けて波形を復元する学習グラフを構築します。"),
    symbols: ["autograd::Program", "autograd::Builder::centered_stft", "autograd::Builder::istft"],
    code: `use fast_audio::{
    BinaryOp, ReduceOp, Result, Tensor, UnaryOp,
    autograd::{Builder, Program},
};

pub fn build_spectral_mask_graph(
    batch: usize,
    length: usize,
    fft_size: usize,
    hop: usize,
    sqrt_hann: &Tensor,
) -> Result<Program> {
    let bins = fft_size / 2 + 1;
    let mut b = Builder::new()?;
    let x      = b.leaf([batch, length], true)?;
    let mask   = b.leaf([1, 1, bins, 2], true)?;
    let bias   = b.leaf([1, 1, bins, 2], true)?;
    let target = b.leaf([batch, length], false)?;

    // Linear spectral barriers: zero saved forward activations required for VJP
    let s0   = b.centered_stft(x, fft_size, hop, Some(sqrt_hann))?;
    let s1   = b.binary(BinaryOp::Mul, s0, mask)?;
    let s2   = b.binary(BinaryOp::Add, s1, bias)?;
    let y    = b.istft(s2, length, fft_size, hop, Some(sqrt_hann))?;

    // Post-iSTFT MSE loss + SGD automatically fuse into a single tiled/NVRTC tail
    let diff = b.binary(BinaryOp::Sub, y, target)?;
    let sq   = b.unary(UnaryOp::Square, diff)?;
    let loss = b.reduce(ReduceOp::Mean, sq, &[0, 1], false)?;
    b.finish(&[loss])
}`,
  },
  {
    id: 'views-versions',
    filename: 'views_and_storage.rs',
    title: words("Strided views", "张量视图", "ストライド付きビュー"),
    description: words("Create a strided layout and check how storage updates affect tracked views.", "创建带步幅的布局，观察存储更新对跟踪视图的影响。", "ストライド付きのレイアウトを作成し、ストレージの更新がビューに与える影響を調べます。"),
    symbols: ["Layout", "Tracked", "Tensor::view"],
    code: `use fast_audio::{Layout, Result, Tensor, Tracked};

pub fn checked_strided_views() -> Result<()> {
    // Separate logical geometry from contiguous storage
    let base = Layout::contiguous([2, 3, 4])?;
    let transposed = base.permute(&[2, 0, 1])?;       // [4, 2, 3], zero copy
    let reversed   = transposed.slice(0, 3, 4, -1)?;  // Negative stride, bounds checked

    // Opt-in mutation version tracking (ordinary Tensor keeps 48-byte footprint)
    let mut tracked = Tracked::new(Tensor::zeros([2, 3, 4])?)?;
    let saved_ver = tracked.version();

    // Immutable read view preserves generation; overlapping broadcasts allowed
    {
        let read_view = tracked.read().view(&reversed)?;
        assert_eq!(read_view.layout().shape().dims(), &[4, 2, 3]);
    }

    // Exclusive write advances generation BEFORE exposing mutable access
    let _mut_view = tracked.write()?.view_mut(&reversed)?; // Requires injectivity proof
    assert!(tracked.check_version(saved_ver).is_err());     // Stale saved value rejected
    Ok(())
}`,
  },
];
