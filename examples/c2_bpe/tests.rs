use super::fit::fit;
use super::model::{pieces, ByteBpe, Pair, VOCAB};
use std::collections::BTreeMap;

fn scratch_dir(tag: &str) -> std::path::PathBuf {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("auralis-bbpe-{tag}-{}-{stamp}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    dir
}

// Slow oracle: keep duplicate words and recount every pair after each merge.
fn replace(mut ids: &[u16], pair: Pair, new_id: u16) -> Vec<u16> {
    let mut out = Vec::new();
    while let Some(&first) = ids.first() {
        if ids.starts_with(&[pair.0, pair.1]) {
            out.push(new_id);
            ids = &ids[2..];
        } else {
            out.push(first);
            ids = &ids[1..];
        }
    }
    out
}

fn reference_fit(sample: &[u8]) -> Vec<Pair> {
    let mut words: Vec<Vec<u16>> = pieces(sample)
        .map(|w| w.iter().copied().map(u16::from).collect())
        .collect();
    let mut merges = Vec::new();
    loop {
        let mut counts = BTreeMap::new();
        for w in &words {
            for p in w.windows(2) {
                *counts.entry((p[0], p[1])).or_insert(0) += 1;
            }
        }
        let mut best = None;
        let mut max = 1;
        for (pair, count) in counts {
            if count > max {
                max = count;
                best = Some(pair);
            }
        }
        let Some(pair) = best else {
            return merges;
        };
        for w in &mut words {
            *w = replace(w, pair, 256 + merges.len() as u16);
        }
        merges.push(pair);
    }
}

fn check_oracle(sample: &[u8]) {
    let merges = reference_fit(sample);
    let model = fit(sample, 256 + merges.len()).unwrap();
    assert_eq!(model.merges(), merges.as_slice(), "{sample:?}");
    for text in [sample, b"aaababa bababa! abbaaaba".as_slice()] {
        let mut expected = Vec::new();
        for word in pieces(text) {
            let mut ids: Vec<u16> = word.iter().copied().map(u16::from).collect();
            for (i, &pair) in merges.iter().enumerate() {
                ids = replace(&ids, pair, 256 + i as u16);
            }
            expected.extend(ids);
        }
        assert_eq!(model.encode(text), expected, "{sample:?} -> {text:?}");
        assert_eq!(model.decode(&expected).unwrap(), text);
    }
}

#[test]
fn exhaustive_small_samples_and_overlapping_pairs() {
    for n in 1..=9 {
        for mask in 0..(1 << n) {
            let sample: Vec<u8> = (0..n)
                .map(|i| b'a' + ((mask >> i) & 1) as u8)
                .collect();
            check_oracle(&sample);
        }
    }
    check_oracle(b"aa aa aa aa bbb bbb abababa ababababa!11!!11!!");
    check_oracle(&[b'a'; 131]);
}

#[test]
fn piece_boundaries_are_lossless_and_limit_merges() {
    let text = "año42!  sol".as_bytes();
    let parts: Vec<_> = pieces(text).collect();
    assert_eq!(parts, vec!["año".as_bytes(), b"42", b"!", b"  ", b"sol"]);
    let long = [0xff; 130];
    let parts: Vec<_> = pieces(&long).collect();
    assert_eq!(parts.concat(), long);
    assert!(parts.iter().all(|p| (1..=64).contains(&p.len())));
    assert!(fit(b"a1! a1! a1! ", 257).is_err());
}

#[test]
fn multilingual_unseen_and_binary_roundtrips() {
    let sample = "¡Hola! Hello! Olá! Bon dia! Bos días! Ça va? Ciao! ".repeat(3);
    let model = fit(sample.as_bytes(), 268).unwrap();
    let saved = model.to_bytes();
    let loaded = ByteBpe::from_bytes(&saved).unwrap();
    assert_eq!(loaded.to_bytes(), saved);
    let binary: Vec<u8> = (0..=255).collect();
    let split_utf8 = "a".repeat(63) + "ñ🎵";
    for text in [
        sample.as_bytes(),
        split_utf8.as_bytes(),
        "漢字 🪐 e\u{301} Привет".as_bytes(),
        &binary,
        b"",
    ] {
        let ids = loaded.encode(text);
        assert_eq!(ids, model.encode(text));
        assert_eq!(loaded.decode(&ids).unwrap(), text);
    }
}

#[test]
fn invalid_or_unreachable_vocabularies() {
    assert!(fit(b"", 256).is_err());
    assert!(fit(b"aaaa", 255).is_err());
    assert!(fit(b"aaaa", VOCAB + 1).is_err());
    assert!(fit(b"abc", 257).is_err());
    assert!(fit(b"aaaa", 258).is_err());
    assert!(ByteBpe::from_merges(vec![(256, 0)]).is_err());
    assert!(ByteBpe::from_merges(vec![(0, 0), (0, 0)]).is_err());
    assert!(ByteBpe::from_merges(vec![(97, 49)]).is_err()); // letter + digit
    assert!(ByteBpe::from_merges(vec![(97, 97), (97, 256)]).is_err()); // aaa -> aa, a
    let base = fit(b"x", 256).unwrap();
    assert!(base.decode(&[256]).is_err());
    assert!(ByteBpe::from_bytes(&[]).is_err());
}

#[test]
fn reaches_exactly_32000_with_repeated_triplets() {
    let letters = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    let mut sample = Vec::new();
    for i in 0..35_000 {
        for pos in [i / (52 * 52), i / 52 % 52, i % 52] {
            sample.push(letters[pos]);
        }
        sample.push(b' ');
    }
    sample.extend_from_within(..);
    let dir = scratch_dir("fit");
    let name = |file: &str| dir.join(file).to_str().unwrap().to_owned();
    let input = name("train.txt");
    let output = name("model.bbpe");
    std::fs::write(&input, &sample).unwrap();
    let args = ["fit".into(), output.clone(), input.clone()];
    assert!(super::run(&args).unwrap().contains("merges=31744"));
    let raw = std::fs::read(&output).unwrap();
    // Independently computed from a per-triplet update in Python.
    assert_eq!(raw.len(), 126_994);
    assert_eq!(&raw[126_986..], &0xc248_3286_9582_abf1u64.to_le_bytes());
    let model = super::load(&output).unwrap();
    assert_eq!(model.vocab_size(), 32_000);
    let ids = model.encode(&sample);
    assert_eq!(ids.len(), 147_780);
    assert!(ids.contains(&31_999));
    assert_eq!(model.decode(&ids).unwrap(), sample);

    let encoded = super::run(&["encode".into(), output.clone(), "Lgt".into()]).unwrap();
    assert_eq!(encoded, "[31999]\n");
    let gl = name("gl.txt");
    let es = name("es.txt");
    std::fs::write(&gl, "Que tal, Ourense?").unwrap();
    std::fs::write(&es, "¡Buenos días!").unwrap();
    let report = super::run(&[
        "audit".into(), output.clone(), format!("gl={gl}"), format!("es={es}"),
    ]).unwrap();
    assert_eq!(report.matches("exact=true").count(), 2);
    assert!(report.starts_with("lang=es "));
    assert!(super::save_new(&output, b"wrong").is_err());
    assert_eq!(std::fs::read(&output).unwrap(), raw);
    assert_eq!(std::fs::read(&input).unwrap(), sample);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn rejects_corruption_truncation_trailing_bytes_and_old_formats() {
    let raw = fit(b"abcd abcd", 259).unwrap().to_bytes();
    for n in 0..raw.len() {
        assert!(ByteBpe::from_bytes(&raw[..n]).is_err());
        let mut bad = raw.clone();
        bad[n] ^= 1;
        assert!(ByteBpe::from_bytes(&bad).is_err());
    }
    let mut extra = raw.clone();
    extra.push(0);
    assert!(ByteBpe::from_bytes(&extra).is_err());
    let mut old = raw;
    old[..8].copy_from_slice(b"AURLIS03");
    assert!(ByteBpe::from_bytes(&old).is_err());
}

#[test]
fn audit_counts_tokens_instead_of_characters() {
    let dir = scratch_dir("audit");
    let es = dir.join("es.txt");
    let gl = dir.join("gl.txt");
    std::fs::write(&es, "aaaa").unwrap();
    std::fs::write(&gl, "b").unwrap();
    let a = format!("es={}", es.display());
    let b = format!("gl={}", gl.display());
    let model = fit(b"aaaa aaaa", 258).unwrap();
    let report = super::audit(&model, &[a.clone(), b]).unwrap();
    assert_eq!(report.matches("sample_pct=50.000").count(), 2);
    assert!(super::audit(&model, &[a.clone(), a]).is_err());
    assert!(super::audit(&model, &["bad".into()]).is_err());
    assert!(super::read_limited(es.to_str().unwrap(), 3).is_err());
    let output = dir.join("too-small.bbpe");
    let args = ["fit".into(), output.to_str().unwrap().into(), es.to_str().unwrap().into()];
    assert!(super::run(&args).is_err());
    assert!(!output.exists());
    std::fs::remove_dir_all(dir).unwrap();
}
