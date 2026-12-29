// The C2 corpus builder with synthetic parquet files, no network. Skipped
// inside Python when pyarrow is not installed.
#[cfg(target_os = "linux")]
#[test]
fn c2_corpus_builder() {
    let status = std::process::Command::new("python3")
        .args(["-B", "-m", "unittest", "-v", "scripts/test_fetch_c2_corpus.py"])
        .env("AURALIS_TEST_BIN", env!("CARGO_BIN_EXE_auralis"))
        .status()
        .expect("run the C2 corpus tests with Python 3");
    assert!(status.success());
}

// The multilingual C2 corpus builder (c2-multi), same conditions.
#[cfg(target_os = "linux")]
#[test]
fn c2m_corpus_builder() {
    let status = std::process::Command::new("python3")
        .args(["-B", "-m", "unittest", "-v", "scripts/test_fetch_c2m_corpus.py"])
        .env("AURALIS_TEST_BIN", env!("CARGO_BIN_EXE_auralis"))
        .status()
        .expect("run the multilingual C2 corpus tests with Python 3");
    assert!(status.success());
}

// c2-multi plus the own crawl (c2-multi-crawl): site selection, batch dir
// cleanup, shards and manifest order, without Auralis-Crawl.
#[cfg(target_os = "linux")]
#[test]
fn c2m_crawl_builder() {
    let status = std::process::Command::new("python3")
        .args(["-B", "-m", "unittest", "-v", "scripts/test_build_c2m_crawl.py"])
        .status()
        .expect("run the c2-multi-crawl tests with Python 3");
    assert!(status.success());
}
