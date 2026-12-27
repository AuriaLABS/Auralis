// Run both the HTTP contract tests and the checkpoint-to-browser path on Linux.
#[cfg(target_os = "linux")]
#[test]
fn web_chat_with_native_checkpoint() {
    let status = std::process::Command::new("python3")
        .current_dir("web")
        .args(["-B", "-m", "unittest", "-v", "test_server", "test_inference"])
        .env("AURALIS_TEST_BIN", env!("CARGO_BIN_EXE_auralis"))
        .env("AURALIS_DEVICE", "cpu")
        .env("AURALIS_THREADS", "1")
        .status()
        .expect("run the local web chat tests with Python 3");
    assert!(status.success());
}
