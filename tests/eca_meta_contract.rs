#![cfg(feature = "eca")]
use auralis::eca::{metacognition::*, *};
fn d(n: u8) -> Digest {
    Digest::from_host([n; 32]).unwrap()
}
fn key(model: u8) -> CalibrationKey {
    CalibrationKey::from_state(
        SelfState::from_host(
            Binding::from_host([1; 16], [2; 16], [3; 16]).unwrap(),
            d(model),
            d(2),
            d(3),
            d(4),
            Capabilities::from_host(1).unwrap(),
            128,
            32,
        )
        .unwrap(),
    )
}
fn fixture() -> Calibration {
    let logits = [4.0, 0.0];
    let rows = (0..40)
        .map(|i| CalibrationRow {
            logits: &logits,
            target: usize::from(i % 4 == 0),
        })
        .collect::<Vec<_>>();
    fit(key(8), &rows).unwrap()
}
#[test]
fn overconfidence_temperature_reduces_log_loss_on_controlled_calibration_fixture() {
    let cal = fixture();
    assert_eq!(cal.rows(), 40);
    assert!(cal.temperature() > 1.0);
    let raw = estimate_raw(&[4., 0.]).unwrap();
    let est = estimate(cal, key(8), &[4., 0.]).unwrap();
    assert_eq!(est.prediction, raw.prediction);
    assert!((est.probability - 0.75).abs() < (raw.probability - 0.75).abs());
}
#[test]
fn full_vocabulary_probability_and_stable_tie() {
    let est = estimate_raw(&[0., 0., 0., 0.]).unwrap();
    assert_eq!(est.prediction, 0);
    assert_eq!(est.probability, 0.25);
    let ext = estimate_raw(&[f32::MAX, -f32::MAX]).unwrap();
    assert_eq!(ext.probability, 1.0);
}
#[test]
fn invalid_logit_vectors_fail_closed() {
    for x in [
        &[][..],
        &[1.][..],
        &[0., f32::NAN][..],
        &[0., f32::INFINITY][..],
        &[f32::NEG_INFINITY, 0.][..],
    ] {
        assert_eq!(estimate_raw(x), Err(MetaError::InvalidLogits));
    }
    assert_eq!(
        estimate_raw(&vec![0.; 65537]),
        Err(MetaError::InvalidLogits)
    );
}
#[test]
fn independent_scope_digests_and_vocab_mismatch_rejected() {
    let cal = fixture();
    assert_eq!(
        estimate(cal, key(9), &[4., 0.]),
        Err(MetaError::BindingMismatch)
    );
    assert_eq!(
        estimate(cal, key(8), &[4., 0., 1.]),
        Err(MetaError::VocabularyMismatch)
    );
}
#[test]
fn calibration_rejects_bad_rows() {
    let small = [CalibrationRow {
        logits: &[1., 0.],
        target: 0,
    }];
    assert_eq!(fit(key(8), &small), Err(MetaError::InvalidCalibrationSet));
    let wrong = (0..32)
        .map(|_| CalibrationRow {
            logits: &[1., 0.],
            target: 2,
        })
        .collect::<Vec<_>>();
    assert_eq!(fit(key(8), &wrong), Err(MetaError::InvalidLabel));
    let mix = (0..32)
        .map(|i| CalibrationRow {
            logits: if i == 0 { &[1., 0.] } else { &[1., 0., 2.] },
            target: 0,
        })
        .collect::<Vec<_>>();
    assert_eq!(fit(key(8), &mix), Err(MetaError::VocabularyMismatch));
}
#[test]
fn absence_never_responds_even_at_probability_one() {
    let report = decide(
        fixture(),
        key(8),
        &[1000., 0.],
        EvidenceStatus::Missing,
        &[0, 1],
        0.,
    )
    .unwrap();
    assert_eq!(report.decision, Decision::Abstain);
    assert_eq!(report.estimate.probability, 1.);
}
#[test]
fn suspect_evidence_always_verifies() {
    for status in [
        EvidenceStatus::Conflicting,
        EvidenceStatus::Stale,
        EvidenceStatus::Unverified,
    ] {
        assert_eq!(
            decide(fixture(), key(8), &[1000., 0.], status, &[0, 1], 0.)
                .unwrap()
                .decision,
            Decision::Verify
        );
    }
}
#[test]
fn confidence_and_candidates_both_required() {
    let c = fixture();
    assert_eq!(
        decide(
            c,
            key(8),
            &[0., 0.],
            EvidenceStatus::Supported,
            &[0, 1],
            0.8
        )
        .unwrap()
        .decision,
        Decision::Verify
    );
    assert_eq!(
        decide(c, key(8), &[1000., 0.], EvidenceStatus::Supported, &[1], 0.)
            .unwrap()
            .decision,
        Decision::Verify
    );
    assert_eq!(
        decide(
            c,
            key(8),
            &[1000., 0.],
            EvidenceStatus::Supported,
            &[0, 1],
            0.8
        )
        .unwrap()
        .decision,
        Decision::Respond { token: 0 }
    );
}
#[test]
fn malformed_policy_rejected() {
    for t in [f64::NAN, -0.01, 1.1] {
        assert_eq!(
            decide(
                fixture(),
                key(8),
                &[1., 0.],
                EvidenceStatus::Supported,
                &[0, 1],
                t
            ),
            Err(MetaError::InvalidThreshold)
        );
    }
    for ids in [&[][..], &[0, 0][..], &[2][..]] {
        assert_eq!(
            decide(
                fixture(),
                key(8),
                &[1., 0.],
                EvidenceStatus::Supported,
                ids,
                0.8
            ),
            Err(MetaError::InvalidCandidates)
        );
    }
}
