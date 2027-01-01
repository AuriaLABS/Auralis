#![cfg(feature = "eca")]
use auralis::eca::*;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
fn b(owner: u8) -> Binding {
    Binding::from_host([1; 16], [2; 16], [owner; 16]).unwrap()
}
fn d(n: u8) -> Digest {
    Digest::from_host([n; 32]).unwrap()
}
fn s(binding: Binding, model: u8, bits: u8, budget: u32) -> SelfState {
    SelfState::from_host(
        binding,
        d(model),
        d(2),
        d(3),
        d(4),
        Capabilities::from_host(bits).unwrap(),
        1024,
        budget,
    )
    .unwrap()
}
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static N: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "eca-test-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn identity_follows_host_without_losing_lineage() {
    let a = s(b(3), 9, 7, 128);
    let next = s(b(3), 10, 1, 16);
    assert_eq!(a.binding(), next.binding());
    assert_ne!(a.model(), next.model());
    assert_eq!(next.tokenizer(), a.tokenizer());
    assert_eq!(next.config(), a.config());
    assert_eq!(next.policy(), a.policy());
    assert_eq!(next.context_tokens(), 1024);
    assert_eq!(next.memory_schema(), 1);
    assert!(!next.capabilities().contains(Capabilities::MOCK_TOOL));
    assert_eq!(next.budget_tokens(), 16);
}
#[test]
fn malformed_identity_rejected() {
    assert_eq!(
        Binding::from_host([0; 16], [2; 16], [3; 16]),
        Err(Error::InvalidIdentity)
    );
    assert_eq!(Digest::from_host([0; 32]), Err(Error::InvalidEvidence));
    assert_eq!(Capabilities::from_host(128), Err(Error::InvalidIdentity));
    assert_eq!(
        SelfState::from_host(
            b(3),
            d(1),
            d(2),
            d(3),
            d(4),
            Capabilities::from_host(1).unwrap(),
            512,
            513
        ),
        Err(Error::InvalidIdentity)
    );
    assert_eq!(
        SelfState::from_host(
            b(3),
            d(1),
            d(2),
            d(3),
            d(4),
            Capabilities::from_host(1).unwrap(),
            0,
            0
        ),
        Err(Error::InvalidIdentity)
    );
}
#[test]
fn round_trip_and_provenance_after_model_swap() {
    let a = s(b(3), 9, 7, 128);
    let next = s(b(3), 10, 1, 16);
    let mut l = Ledger::new(b(3));
    let old = l
        .append(
            a,
            Event::CheckpointObserved,
            Origin::Runtime,
            Outcome::Observed,
            d(20),
        )
        .unwrap();
    let new = l
        .append(
            next,
            Event::CheckpointObserved,
            Origin::Runtime,
            Outcome::Observed,
            d(21),
        )
        .unwrap();
    let snapshot = l.encode(b(3)).unwrap();
    let restored = Ledger::decode(b(3), &snapshot).unwrap();
    assert_eq!(restored.encode(b(3)).unwrap(), snapshot);
    assert_eq!(restored.get(b(3), 1).unwrap(), Some(old));
    assert_eq!(
        restored.latest(b(3), Event::CheckpointObserved).unwrap(),
        Some(new)
    );
    assert_eq!(restored.get(b(3), 1).unwrap().unwrap().model(), d(9));
    assert_eq!(restored.get(b(3), 2).unwrap().unwrap().evidence(), d(21));
    assert_eq!(restored.get(b(3), 3).unwrap(), None);
    assert_eq!(restored.get(b(3), 0).unwrap(), None);
    assert_eq!(restored.latest(b(3), Event::Evaluation).unwrap(), None);
}
#[test]
fn isolation_all_operations() {
    let bind = b(3);
    let mut l = Ledger::new(bind);
    l.append(
        s(bind, 9, 7, 128),
        Event::Evaluation,
        Origin::Reviewer,
        Outcome::Verified,
        d(20),
    )
    .unwrap();
    let bytes = l.encode(bind).unwrap();
    for other in [
        b(4),
        Binding::from_host([9; 16], [2; 16], [3; 16]).unwrap(),
        Binding::from_host([1; 16], [9; 16], [3; 16]).unwrap(),
    ] {
        assert_eq!(l.get(other, 1), Err(Error::BindingMismatch));
        assert_eq!(
            l.latest(other, Event::Evaluation),
            Err(Error::BindingMismatch)
        );
        assert_eq!(l.len(other), Err(Error::BindingMismatch));
        assert_eq!(l.encode(other), Err(Error::BindingMismatch));
        assert_eq!(Ledger::decode(other, &bytes), Err(Error::BindingMismatch));
        assert_eq!(
            l.append(
                s(other, 9, 7, 128),
                Event::Evaluation,
                Origin::Reviewer,
                Outcome::Verified,
                d(21)
            ),
            Err(Error::BindingMismatch)
        );
    }
    assert_eq!(l.encode(bind).unwrap(), bytes);
}
#[test]
fn false_claim_and_wrong_origin_do_not_mutate() {
    let state = s(b(3), 9, 7, 128);
    let mut l = Ledger::new(b(3));
    for (event, origin, outcome) in [
        (Event::ToolResult, Origin::Sandbox, Outcome::Verified),
        (Event::Evaluation, Origin::Runtime, Outcome::Verified),
        (
            Event::CheckpointObserved,
            Origin::Reviewer,
            Outcome::Observed,
        ),
        (
            Event::CheckpointObserved,
            Origin::Runtime,
            Outcome::Simulated,
        ),
    ] {
        assert_eq!(
            l.append(state, event, origin, outcome, d(20)),
            Err(Error::InvalidEvidence)
        );
    }
    assert_eq!(l.len(b(3)), Ok(0));
    let simulated = l
        .append(
            state,
            Event::ToolResult,
            Origin::Sandbox,
            Outcome::Simulated,
            d(20),
        )
        .unwrap();
    assert_eq!(simulated.outcome(), Outcome::Simulated);
    assert_eq!(simulated.origin(), Origin::Sandbox);
}
#[test]
fn every_single_byte_corruption_and_truncation_rejected() {
    let mut l = Ledger::new(b(3));
    l.append(
        s(b(3), 9, 7, 128),
        Event::Evaluation,
        Origin::Reviewer,
        Outcome::Verified,
        d(20),
    )
    .unwrap();
    let bytes = l.encode(b(3)).unwrap();
    for n in 0..bytes.len() {
        let mut bad = bytes.clone();
        bad[n] ^= 1;
        assert!(
            Ledger::decode(b(3), &bad).is_err(),
            "corruption at byte {n}"
        );
        assert!(
            Ledger::decode(b(3), &bytes[..n]).is_err(),
            "truncation at byte {n}"
        );
    }
    let mut future = bytes.clone();
    future[4] = 2;
    assert_eq!(
        Ledger::decode(b(3), &future),
        Err(Error::UnsupportedVersion)
    );
    let mut trailing = bytes;
    trailing.push(0);
    assert_eq!(Ledger::decode(b(3), &trailing), Err(Error::Corrupt));
    assert_eq!(
        Ledger::decode(b(3), &vec![0; 1_048_576]),
        Err(Error::Corrupt)
    );
}
#[test]
fn capacity_fail_closed_and_monotonic() {
    let state = s(b(3), 9, 7, 128);
    let mut l = Ledger::new(b(3));
    for id in 1..=4096 {
        assert_eq!(
            l.append(
                state,
                Event::ToolResult,
                Origin::Sandbox,
                Outcome::Simulated,
                d(20)
            )
            .unwrap()
            .id(),
            id
        );
    }
    let before = l.encode(b(3)).unwrap();
    assert_eq!(
        l.append(
            state,
            Event::ToolResult,
            Origin::Sandbox,
            Outcome::Simulated,
            d(20)
        ),
        Err(Error::Capacity)
    );
    assert_eq!(l.encode(b(3)).unwrap(), before);
    assert_eq!(Ledger::decode(b(3), &before).unwrap().len(b(3)), Ok(4096));
}
#[test]
fn restart_atomic_snapshot_and_changed_state() {
    let dir = Temp::new();
    let p = dir.0.join("ledger");
    let a = s(b(3), 9, 7, 128);
    let next = s(b(3), 10, 1, 16);
    let mut e = open(true, a, None).unwrap();
    e.ledger_mut()
        .unwrap()
        .append(
            a,
            Event::CheckpointObserved,
            Origin::Runtime,
            Outcome::Observed,
            d(20),
        )
        .unwrap();
    save_atomic(&e, b(3), &p).unwrap();
    let mut restored = open(true, next, Some(&p)).unwrap();
    assert_eq!(restored.state(), Some(next));
    assert_eq!(
        restored
            .ledger()
            .unwrap()
            .get(b(3), 1)
            .unwrap()
            .unwrap()
            .model(),
        d(9)
    );
    restored
        .ledger_mut()
        .unwrap()
        .append(
            next,
            Event::Evaluation,
            Origin::Reviewer,
            Outcome::Verified,
            d(21),
        )
        .unwrap();
    save_atomic(&restored, b(3), &p).unwrap();
    let reopened = open(true, next, Some(&p)).unwrap();
    assert_eq!(reopened, restored);
    assert_eq!(std::fs::read_dir(&dir.0).unwrap().count(), 1);
    let bytes = std::fs::read(&p).unwrap();
    assert_eq!(
        save_atomic(&restored, b(4), &p),
        Err(Error::BindingMismatch)
    );
    assert_eq!(std::fs::read(&p).unwrap(), bytes);
    assert_eq!(
        open(true, s(b(4), 10, 1, 16), Some(&p)),
        Err(Error::BindingMismatch)
    );
}
#[test]
fn disabled_state_never_opens_or_saves() {
    let dir = Temp::new();
    let missing = dir.0.join("missing");
    let off = open(false, s(b(3), 9, 7, 128), Some(&missing)).unwrap();
    assert_eq!(off, Experiment::Disabled);
    assert_eq!(off.state(), None);
    assert!(off.ledger().is_none());
    assert_eq!(save_atomic(&off, b(3), &missing), Err(Error::Disabled));
    assert_eq!(std::fs::read_dir(&dir.0).unwrap().count(), 0);
    assert_eq!(
        open(true, s(b(3), 9, 7, 128), Some(&missing)),
        Err(Error::Io)
    );
}
#[test]
fn failed_save_preserves_previous_snapshot() {
    let dir = Temp::new();
    let p = dir.0.join("ledger");
    let state = s(b(3), 9, 7, 128);
    let e = open(true, state, None).unwrap();
    save_atomic(&e, b(3), &p).unwrap();
    let before = std::fs::read(&p).unwrap();
    assert_eq!(save_atomic(&e, b(3), &p.join("impossible")), Err(Error::Io));
    assert_eq!(std::fs::read(&p).unwrap(), before);
    assert!(open(true, state, Some(&dir.0)).is_err());
}
#[test]
fn corrupt_existing_snapshot_never_becomes_empty() {
    let dir = Temp::new();
    let p = dir.0.join("ledger");
    std::fs::write(&p, b"bad snapshot").unwrap();
    assert_eq!(
        open(true, s(b(3), 9, 7, 128), Some(&p)),
        Err(Error::Corrupt)
    );
    assert_eq!(std::fs::read(&p).unwrap(), b"bad snapshot");
}

#[cfg(unix)]
#[test]
fn symlink_snapshot_rejected_before_read() {
    let dir = Temp::new();
    let real = dir.0.join("real");
    let link = dir.0.join("link");
    let state = s(b(3), 9, 7, 128);
    save_atomic(&open(true, state, None).unwrap(), b(3), &real).unwrap();
    std::os::unix::fs::symlink(&real, &link).unwrap();
    assert_eq!(open(true, state, Some(&link)), Err(Error::InvalidPath));
}
