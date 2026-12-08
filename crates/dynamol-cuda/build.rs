use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=src/point.cu");
    println!("cargo:rerun-if-changed=src/resident_nve.cuh");
    println!("cargo:rerun-if-changed=src/fast_nve.cuh");
    println!("cargo:rerun-if-changed=src/compact_float_math.cuh");
    println!("cargo:rerun-if-changed=src/half_nve.cuh");
    println!("cargo:rerun-if-changed=src/device_nve_list.cuh");
    println!("cargo:rerun-if-changed=src/compact_nve.cuh");
    println!("cargo:rerun-if-changed=src/m3_kernels.cu");
    println!("cargo:rerun-if-changed=src/resident_m3.cu");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo OUT_DIR"));
    let windows = env::var("CARGO_CFG_TARGET_OS").unwrap() == "windows";
    let library = out.join(if windows {
        "dynamol_cuda.lib"
    } else {
        "libdynamol_cuda.a"
    });
    let mut compiler = Command::new("nvcc");
    compiler.args([
        "--lib",
        "-std=c++17",
        "-arch=sm_120",
        "--fmad=false",
        "-Werror",
        "all-warnings",
    ]);
    if windows {
        compiler.args([
            "-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH",
            "-Xcompiler",
            "/WX,/MD,/utf-8,/Zc:preprocessor",
        ]);
    } else {
        compiler.args(["-Xcompiler", "-Wall,-Wextra,-Werror,-fPIC"]);
    }
    let status = compiler
        .arg("src/point.cu")
        .arg("src/m3_kernels.cu")
        .arg("src/resident_m3.cu")
        .arg("-o")
        .arg(&library)
        .status()
        .expect("nvcc is required for the CUDA prototype");
    assert!(status.success(), "CUDA prototype compilation failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=dynamol_cuda");
    let toolkit =
        PathBuf::from(env::var_os("CUDA_PATH").expect("set CUDA_PATH to the installed toolkit"));
    let libraries = toolkit.join(if windows { "lib/x64" } else { "lib64" });
    println!("cargo:rustc-link-search=native={}", libraries.display());
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cufft");
    if !windows {
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
}
