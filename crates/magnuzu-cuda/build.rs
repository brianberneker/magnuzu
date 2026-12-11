//! Compiles each `kernels/*.cu` file to PTX for sm_86, sm_89, and sm_120 when the `cuda` feature is on.
//! Output is `<kernel>_sm<major><minor>.ptx` in `OUT_DIR`; the directory is exported as `MAGNUZU_PTX_DIR`.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

const ARCHS: [&str; 3] = ["86", "89", "120"];

fn main() {
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-env-changed=NVCC");
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    let nvcc = env::var("NVCC").unwrap_or_else(|_| "nvcc".to_string());
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("cargo sets OUT_DIR"));
    let mut kernels: Vec<PathBuf> = fs::read_dir("kernels")
        .expect("kernels/ directory must exist")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "cu"))
        .collect();
    kernels.sort();

    for src in &kernels {
        println!("cargo:rerun-if-changed={}", src.display());
        let stem = src
            .file_stem()
            .expect("kernel has a file name")
            .to_string_lossy();
        for arch in ARCHS {
            let ptx = out_dir.join(format!("{stem}_sm{arch}.ptx"));
            let status = Command::new(&nvcc)
                .args(["-ptx", &format!("-arch=sm_{arch}"), "-o"])
                .arg(&ptx)
                .arg(src)
                .status()
                .unwrap_or_else(|e| {
                    panic!("failed to launch {nvcc}: {e} (the cuda feature needs the CUDA toolkit)")
                });
            assert!(
                status.success(),
                "nvcc failed for {} sm_{arch}",
                src.display()
            );
        }
    }
    println!("cargo:rustc-env=MAGNUZU_PTX_DIR={}", out_dir.display());
}
