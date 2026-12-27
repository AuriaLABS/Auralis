// Run the shell fixtures and check the log parser against the actual CLI in CI.
#[cfg(target_os = "linux")]
#[test]
fn c2_vocabulary_report_and_resume() {
    let status = std::process::Command::new("bash")
        .arg("scripts/test_ab_vocab.sh")
        .arg(env!("CARGO_BIN_EXE_auralis"))
        .status()
        .expect("run C2 regression tests with bash");
    assert!(status.success());
}
