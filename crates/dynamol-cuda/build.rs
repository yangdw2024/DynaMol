use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
};

fn find_in_path(bin: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let candidate = dir.join(bin);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn find_windows_cl_dir() -> Option<PathBuf> {
    if let Some(cl) = find_in_path("cl.exe") {
        return cl.parent().map(Path::to_path_buf);
    }
    let pf86 = env::var_os("ProgramFiles(x86)")
        .or_else(|| env::var_os("ProgramFiles"))?;
    let vswhere = PathBuf::from(pf86)
        .join("Microsoft Visual Studio")
        .join("Installer")
        .join("vswhere.exe");
    if !vswhere.is_file() {
        return None;
    }
    let out = Command::new(vswhere)
        .args([
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let install_root = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if install_root.is_empty() {
        return None;
    }
    let msvc_root = PathBuf::from(install_root)
        .join("VC")
        .join("Tools")
        .join("MSVC");
    let mut versions: Vec<PathBuf> = std::fs::read_dir(msvc_root)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    versions.sort();
    let latest = versions.pop()?;
    let host_x64 = latest.join("bin").join("Hostx64").join("x64");
    if host_x64.join("cl.exe").is_file() {
        Some(host_x64)
    } else {
        None
    }
}

fn resolve_cuda_toolkit(windows: bool) -> PathBuf {
    for var in ["CUDA_PATH", "CUDA_HOME"] {
        if let Some(val) = env::var_os(var) {
            let p = PathBuf::from(val);
            if p.is_dir() {
                return p;
            }
        }
    }
    let nvcc_name = if windows { "nvcc.exe" } else { "nvcc" };
    if let Some(nvcc_path) = find_in_path(nvcc_name)
        && let Some(bin_dir) = nvcc_path.parent()
        && let Some(root) = bin_dir.parent()
    {
        return root.to_path_buf();
    }
    panic!("CUDA Toolkit not found: set CUDA_PATH / CUDA_HOME or add nvcc to PATH");
}

fn supported_nvcc_archs(nvcc_bin: &Path) -> Vec<String> {
    let Ok(out) = Command::new(nvcc_bin).arg("--list-gpu-arch").output() else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|s| s.trim().replace("compute_", "sm_"))
        .filter(|s| s.starts_with("sm_"))
        .collect()
}

fn detect_local_gpu_arch() -> Option<String> {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let first = String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()?
        .trim()
        .to_string();
    let digits: String = first.chars().filter(|c| c.is_ascii_digit()).collect();
    if digits.len() >= 2 {
        Some(format!("sm_{digits}"))
    } else {
        None
    }
}

fn configure_cuda_arch(compiler: &mut Command, nvcc_bin: &Path) {
    if let Ok(explicit) = env::var("DYNAMOL_CUDA_ARCH") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            let mut last_code: Option<String> = None;
            for arch in trimmed.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                let code = arch.strip_prefix("sm_").unwrap_or(arch);
                compiler.arg(format!("-gencode=arch=compute_{code},code=sm_{code}"));
                last_code = Some(code.to_string());
            }
            if let Some(code) = last_code {
                compiler.arg(format!("-gencode=arch=compute_{code},code=compute_{code}"));
            }
            return;
        }
    }
    let supported = supported_nvcc_archs(nvcc_bin);
    if let Some(local_sm) = detect_local_gpu_arch()
        && (supported.is_empty() || supported.contains(&local_sm))
    {
        compiler.arg(format!("-arch={local_sm}"));
        return;
    }
    let candidates = ["sm_80", "sm_86", "sm_89", "sm_90", "sm_120"];
    let mut added = Vec::new();
    for cand in candidates {
        if supported.contains(&cand.to_string()) {
            let code = cand.trim_start_matches("sm_");
            compiler.arg(format!("-gencode=arch=compute_{code},code={cand}"));
            added.push(code);
        }
    }
    if let Some(last_code) = added.last() {
        compiler.arg(format!(
            "-gencode=arch=compute_{last_code},code=compute_{last_code}"
        ));
    } else {
        compiler.arg("-arch=sm_80");
    }
}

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
    println!("cargo:rerun-if-changed=src/resident_cluster_nb.cuh");
    println!("cargo:rerun-if-changed=src/resident_spme_alchem.cuh");
    println!("cargo:rerun-if-changed=src/resident_bonded_constraints.cuh");
    println!("cargo:rerun-if-changed=src/resident_mlmm_ffi.cuh");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=DYNAMOL_CUDA_ARCH");

    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo OUT_DIR"));
    let windows = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default() == "windows";
    let toolkit = resolve_cuda_toolkit(windows);
    let nvcc_bin = toolkit
        .join("bin")
        .join(if windows { "nvcc.exe" } else { "nvcc" });
    let nvcc_cmd = if nvcc_bin.is_file() {
        nvcc_bin
    } else {
        PathBuf::from("nvcc")
    };

    let library = out.join(if windows {
        "dynamol_cuda.lib"
    } else {
        "libdynamol_cuda.a"
    });
    let mut compiler = Command::new(&nvcc_cmd);
    compiler.args([
        "--lib",
        "-std=c++17",
        "--fmad=false",
        "-Werror",
        "all-warnings",
    ]);
    configure_cuda_arch(&mut compiler, &nvcc_cmd);

    if windows {
        if let Some(cl_dir) = find_windows_cl_dir() {
            compiler.arg("-ccbin").arg(cl_dir);
        }
        compiler.args([
            "-allow-unsupported-compiler",
            "-diag-suppress=161,221",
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
        .expect("nvcc is required when building dynamol-cuda");
    assert!(status.success(), "CUDA kernel library compilation failed");

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=dynamol_cuda");
    let libraries = toolkit.join(if windows { "lib/x64" } else { "lib64" });
    println!("cargo:rustc-link-search=native={}", libraries.display());
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cufft");
    if !windows {
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
}
