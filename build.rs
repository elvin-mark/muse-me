use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=cuda/muse_kernels.cu");
    println!("cargo:rerun-if-changed=cuda/muse_kernels.h");
    println!("cargo:rerun-if-env-changed=CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=NVCC");

    if env::var("CARGO_FEATURE_CUDA").is_err() {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let nvcc = env::var("NVCC").unwrap_or_else(|_| "nvcc".to_string());
    let cuda_arch = env::var("CUDA_ARCH").unwrap_or_else(|_| "sm_80".to_string());

    let obj_path = out_dir.join("muse_kernels.o");
    let lib_path = out_dir.join("libmuse_cuda.a");

    let status = Command::new(&nvcc)
        .args([
            "-O3",
            "--use_fast_math",
            "-std=c++17",
            "-Xcompiler",
            "-fPIC",
            &format!("-arch={cuda_arch}"),
            "-c",
            "cuda/muse_kernels.cu",
            "-o",
        ])
        .arg(&obj_path)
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
