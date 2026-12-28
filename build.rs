use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
    time::SystemTime,
};

fn newest_mtime(paths: &[PathBuf]) -> SystemTime {
    paths
        .iter()
        .filter_map(|p| fs::metadata(p).and_then(|m| m.modified()).ok())
        .max()
        .unwrap_or(SystemTime::UNIX_EPOCH)
}

fn compile_cuda_parallel(cu_files: &[&str], arch: &str, host: Option<&str>, root: Option<&str>) {
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR set by cargo"));
    let nvcc = root
        .map(|r| PathBuf::from(r).join("bin/nvcc"))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| PathBuf::from("nvcc"));

    let mut header_deps = vec![PathBuf::from("build.rs")];
    if let Ok(entries) = fs::read_dir("native") {
        for e in entries.flatten() {
            let p = e.path();
            if p.extension().and_then(|s| s.to_str()) == Some("h") {
                header_deps.push(p);
            }
        }
    }
    let dep_mtime = newest_mtime(&header_deps);

    let sig = format!(
        "mode=whole|arch={arch}|host={}|root={}|opt={}|files={}",
        host.unwrap_or(""),
        root.unwrap_or(""),
        env::var("OPT_LEVEL").unwrap_or_default(),
        cu_files.join(",")
    );
    let sig_path = out_dir.join("fa_cuda_build.sig");
    let sig_matches = fs::read_to_string(&sig_path).ok().as_deref() == Some(sig.as_str());

    let mut objs = Vec::with_capacity(cu_files.len());
    let mut dirty = Vec::new();
    for &src in cu_files {
        let stem = Path::new(src)
            .file_stem()
            .and_then(|s| s.to_str())
            .expect("valid .cu filename");
        let obj = out_dir.join(format!("fa_cu_{stem}.o"));
        let src_mtime = fs::metadata(src)
            .and_then(|m| m.modified())
            .unwrap_or(SystemTime::UNIX_EPOCH);
        let obj_fresh = sig_matches
            && fs::metadata(&obj)
                .and_then(|m| m.modified())
                .map(|m| m > src_mtime && m > dep_mtime)
                .unwrap_or(false);
        if !obj_fresh {
            dirty.push((src, obj.clone()));
        }
        objs.push(obj);
    }

    let gencode_sm = format!("-gencode=arch=compute_{arch},code=sm_{arch}");
    let gencode_ptx = format!("-gencode=arch=compute_{arch},code=compute_{arch}");
    let ccbin_flag = host.map(|h| format!("-ccbin={h}"));
    let inc_root = root.map(|r| format!("-I{r}/include"));

    if !dirty.is_empty() {
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(dirty.len());
        let next = AtomicUsize::new(0);
        let failed = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| {
                    loop {
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        if idx >= dirty.len() || failed.load(Ordering::Relaxed) != 0 {
                            break;
                        }
                        let (src, ref obj) = dirty[idx];
                        let mut cmd = Command::new(&nvcc);
                        cmd.args([
                            "-O3",
                            "-std=c++17",
                            "-m64",
                            "-Xcompiler",
                            "-O3,-fPIC,-ffunction-sections,-fdata-sections,-Wall,-Wextra",
                            &gencode_sm,
                            &gencode_ptx,
                            "-Inative",
                            "-c",
                            src,
                            "-o",
                        ])
                        .arg(obj);
                        if let Some(ref f) = ccbin_flag {
                            cmd.arg(f);
                        }
                        if let Some(ref inc) = inc_root {
                            cmd.arg(inc);
                        }
                        let status = cmd.status().unwrap_or_else(|e| {
                            panic!("failed to spawn nvcc for {src}: {e}");
                        });
                        if !status.success() {
                            failed.store(1, Ordering::Relaxed);
                            eprintln!("nvcc failed compiling {src} with status {status}");
                            break;
                        }
                    }
                });
            }
        });
        assert_eq!(failed.load(Ordering::Relaxed), 0, "CUDA compilation failed");
    }

    let lib_path = out_dir.join("libfast_audio_cuda.a");
    if !dirty.is_empty() || !lib_path.is_file() {
        let _ = fs::remove_file(&lib_path);
        let mut ar = Command::new("ar");
        ar.arg("rcs").arg(&lib_path);
        for obj in &objs {
            ar.arg(obj);
        }
        let status = ar.status().expect("failed to spawn ar");
        assert!(status.success(), "ar rcs failed with status {status}");
        let _ = fs::write(&sig_path, &sig);
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    if let Some(r) = root {
        println!("cargo:rustc-link-search=native={r}/lib64");
    } else if Path::new("/usr/local/cuda/lib64").is_dir() {
        println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    }
    println!("cargo:rustc-link-lib=static=fast_audio_cuda");
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=stdc++");
}

fn main() {
    println!("cargo:rerun-if-changed=native");
    if let Ok(entries) = std::fs::read_dir("native") {
        let mut paths: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_file())
            .collect();
        paths.sort();
        for p in paths {
            println!("cargo:rerun-if-changed={}", p.display());
        }
    }
    for name in ["MKLROOT", "CUDA_ROOT", "CUDA_ARCH", "CUDA_HOST_CXX"] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    if env::var_os("CARGO_FEATURE_MKL").is_some() {
        let root = PathBuf::from(
            env::var("MKLROOT").unwrap_or_else(|_| "/opt/intel/oneapi/mkl/latest".into()),
        );
        let mut build = cc::Build::new();
        build
            .file("native/mkl.c")
            .include(root.join("include"))
            .warnings(true);
        let sys_mkl = PathBuf::from("/usr/include/mkl");
        if sys_mkl.is_dir() {
            build.include(sys_mkl);
        }
        build.compile("fast_audio_mkl");
        for dir in [root.join("lib/intel64"), root.join("lib")] {
            if dir.is_dir() {
                println!("cargo:rustc-link-search=native={}", dir.display());
            }
        }
        println!("cargo:rustc-link-lib=mkl_rt");
    }
    if env::var_os("CARGO_FEATURE_CUDA").is_some() {
        let arch = env::var("CUDA_ARCH").unwrap_or_else(|_| "86".into());
        assert!(
            arch.chars().all(|c| c.is_ascii_digit()),
            "CUDA_ARCH must be numeric"
        );
        let mut cu_files = vec![
            "native/cuda.cu",
            "native/tensor_ops.cu",
            "native/tensor_copy.cu",
            "native/cast.cu",
            "native/view_backward.cu",
            "native/pointwise.cu",
            "native/pointwise_backward.cu",
            "native/matmul.cu",
            "native/cublaslt.cu",
            "native/bmm.cu",
            "native/sdpa.cu",
            "native/conv_backward.cu",
            "native/stft_backward.cu",
            "native/norm.cu",
            "native/softmax.cu",
            "native/structural.cu",
            "native/training.cu",
            "native/nvrtc_fusion.cu",
            "native/reduce.cu",
            "native/audio_ops.cu",
            "native/rope_b3.cu",
            "native/indexing.cu",
            "native/complex.cu",
            "native/bf16_tc.cu",
            "native/sdpa_bf16.cu",
            "native/sdpa_fp16.cu",
            "native/sdpa_masked.cu",
        ];
        if env::var_os("CARGO_FEATURE_CUDNN").is_some() {
            cu_files.extend(["native/cudnn.cu", "native/cudnn_tc.cu", "native/gru.cu"]);
        }
        let host = env::var("CUDA_HOST_CXX").ok();
        let root = env::var("CUDA_ROOT").ok();
        compile_cuda_parallel(&cu_files, &arch, host.as_deref(), root.as_deref());
        if env::var_os("CARGO_FEATURE_CUDNN").is_some() {
            println!("cargo:rustc-link-lib=cudnn");
        }
        println!("cargo:rustc-link-lib=cublas");
        println!("cargo:rustc-link-lib=cublasLt");
        println!("cargo:rustc-link-lib=cufft");
        println!("cargo:rustc-link-lib=dl");
    }
    if env::var_os("CARGO_FEATURE_ONEDNN").is_some() {
        cc::Build::new()
            .cpp(true)
            .file("native/onednn.cpp")
            .flag("-std=c++17")
            .flag("-fopenmp")
            .compile("fast_audio_onednn");
        println!("cargo:rustc-link-lib=dnnl");
        println!("cargo:rustc-link-lib=gomp");
    }
}
