use std::{env, process::Command};

fn main() {
    println!("cargo:rustc-check-cfg=cfg(has_cuda)");
    println!("cargo:rerun-if-changed=cuda/vanity.cu");
    println!("cargo:rerun-if-env-changed=VANITY_NO_CUDA");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=CUDAHOSTCXX");

    if env::var_os("VANITY_NO_CUDA").is_some() {
        return;
    }
    let nvcc = env::var("NVCC").unwrap_or_else(|_| "nvcc".into());
    if Command::new(&nvcc).arg("--version").output().is_err() {
        println!("cargo:warning=nvcc not found — building CPU-only (no --gpu)");
        return;
    }

    let arch = env::var("CUDA_ARCH").unwrap_or_else(|_| "native".into());
    let mut build = cc::Build::new();
    build.cuda(true).cudart("static").ccbin(false);
    if let Ok(host) = env::var("CUDAHOSTCXX") {
        build.flag(format!("-ccbin={host}"));
    }
    let res = build
        .flag(format!("-arch={arch}"))
        .flag("-O3")
        .file("cuda/vanity.cu")
        .try_compile("vanitycuda");

    match res {
        Ok(()) => println!("cargo:rustc-cfg=has_cuda"),
        Err(e) => println!("cargo:warning=CUDA build failed, building CPU-only: {e}"),
    }
}
