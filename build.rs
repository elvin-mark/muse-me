use std::env;
use std::path::PathBuf;
use std::process::Command;

fn detect_local_cuda_arch() -> Option<String> {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let first = text.lines().next()?.trim();
    let (maj, min) = first.split_once('.')?;
    let maj_n: u32 = maj.trim().parse().ok()?;
    let min_n: u32 = min.trim().parse().ok()?;
    if maj_n >= 7 {
        Some(format!("sm_{maj_n}{min_n}"))
    } else {
        None
    }
}

fn main() {
    println!("cargo:rerun-if-changed=cuda/muse_kernels.cu");
    println!("cargo:rerun-if-changed=cuda/muse_kernels.h");
    println!("cargo:rerun-if-changed=cuda/common.cuh");
    println!("cargo:rerun-if-changed=cuda/gemm_quant.cuh");
    println!("cargo:rerun-if-changed=cuda/gemm_dense.cuh");
    println!("cargo:rerun-if-changed=cuda/elementwise.cuh");
    println!("cargo:rerun-if-changed=cuda/attention.cuh");
    println!("cargo:rerun-if-env-changed=CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=NVCC");

    if env::var("CARGO_FEATURE_CUDA").is_err() {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let nvcc = env::var("NVCC").unwrap_or_else(|_| "nvcc".to_string());

    let obj_path = out_dir.join("muse_kernels.o");
    let lib_path = out_dir.join("libmuse_cuda.a");

    let mut nvcc_args: Vec<String> = vec![
        "-O3".into(),
        "--use_fast_math".into(),
        "-std=c++17".into(),
        "-Xcompiler".into(),
        "-fPIC".into(),
    ];

    if let Ok(explicit_arch) = env::var("CUDA_ARCH") {
        nvcc_args.push(format!("-arch={explicit_arch}"));
    } else if let Some(detected) = detect_local_cuda_arch() {
        // Compile native SASS + PTX for the detected GPU so it runs at full speed immediately
        // and remains forward-compatible with newer architectures.
        let compute = detected.replacen("sm_", "compute_", 1);
        nvcc_args.push("-gencode".into());
        nvcc_args.push(format!("arch={compute},code={detected}"));
        nvcc_args.push("-gencode".into());
        nvcc_args.push(format!("arch={compute},code={compute}"));
    } else {
        // Portable fatbin covering Turing (T4), Ampere (A100/RTX 30xx), Ada (L4/RTX 40xx),
        // and Hopper/Blackwell via PTX JIT.
        for (arch, code) in [
            ("compute_75", "sm_75"),
            ("compute_80", "sm_80"),
            ("compute_86", "sm_86"),
            ("compute_89", "sm_89"),
            ("compute_89", "compute_89"),
        ] {
            nvcc_args.push("-gencode".into());
            nvcc_args.push(format!("arch={arch},code={code}"));
        }
    }

    nvcc_args.push("-c".into());
    nvcc_args.push("cuda/muse_kernels.cu".into());
    nvcc_args.push("-o".into());
    nvcc_args.push(obj_path.to_string_lossy().into_owned());

    let status = Command::new(&nvcc)
        .args(&nvcc_args)
        .status()
        .unwrap_or_else(|e| {
            panic!("failed to invoke `{nvcc}` (is the CUDA toolkit installed?): {e}")
        });

    assert!(
        status.success(),
        "nvcc failed compiling cuda/muse_kernels.cu"
    );

    let ar_status = Command::new("ar")
        .args(["crus"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("failed to invoke `ar`");
    assert!(ar_status.success(), "ar failed creating libmuse_cuda.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=muse_cuda");

    if let Ok(cuda_path) = env::var("CUDA_PATH") {
        println!("cargo:rustc-link-search=native={cuda_path}/lib64");
    } else {
        println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    }
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=stdc++");
}
