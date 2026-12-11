//! Compiles the `.metal` shaders into one `.metallib` on macOS when the `metal` feature is on.
//! The library path is exported as `MAGNUZU_METALLIB`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-changed=build.rs");

    let is_macos = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos");
    if !is_macos || env::var_os("CARGO_FEATURE_METAL").is_none() {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("cargo sets OUT_DIR"));
    let shader_dir = Path::new("shaders");
    let mut sources: Vec<PathBuf> = fs::read_dir(shader_dir)
        .expect("shaders/ directory must exist")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "metal"))
        .collect();
    sources.sort();

    let mut airs = Vec::new();
    for src in &sources {
        println!("cargo:rerun-if-changed={}", src.display());
        let stem = src
            .file_stem()
            .expect("shader has a file name")
            .to_string_lossy();
        let air = out_dir.join(format!("{stem}.air"));
        run(Command::new("xcrun")
            .args(["-sdk", "macosx", "metal", "-c"])
            .arg(src)
            .arg("-o")
            .arg(&air));
        airs.push(air);
    }

    let metallib = out_dir.join("magnuzu.metallib");
    run(Command::new("xcrun")
        .args(["-sdk", "macosx", "metallib"])
        .args(&airs)
        .arg("-o")
        .arg(&metallib));
    println!("cargo:rustc-env=MAGNUZU_METALLIB={}", metallib.display());
}

fn run(cmd: &mut Command) {
    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("failed to launch {cmd:?}: {e}"));
    assert!(status.success(), "{cmd:?} failed with {status}");
}
