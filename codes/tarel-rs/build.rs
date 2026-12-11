//! See logan-rs/build.rs for the rationale (torch-sys 0.18 + tch 0.18
//! drop torch_cuda/c10_cuda from the NEEDED list under --as-needed).
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        return;
    }
    println!("cargo:rustc-link-arg-bins=-Wl,--no-as-needed");
    println!("cargo:rustc-link-arg-bins=-ltorch_cuda");
    println!("cargo:rustc-link-arg-bins=-lc10_cuda");
    println!("cargo:rustc-link-arg-bins=-Wl,--as-needed");
}
