#![cfg(feature = "eca")]
use auralis::eca::{metacognition::*, selective::*, *};
fn d(n: u8) -> Digest {
    Digest::from_host([n; 32]).unwrap()
}
fn key(n: u8) -> CalibrationKey {
    CalibrationKey::from_state(
        SelfState::from_host(
            Binding::from_host([1; 16], [2; 16], [3; 16]).unwrap(),
            d(n),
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
fn make<'a>(logits: &'a [f32], n: usize, wrong: usize) -> Vec<CalibrationRow<'a>> {
    (0..n)
        .map(|i| CalibrationRow {
            logits,
            target: usize::from(i < wrong),
        })
        .collect()
}
#[test]
fn exact_zero_error_and_edge_bounds() {
    assert_eq!(upper_bound(0, 0), Some(1.));
    assert_eq!(upper_bound(8, 8), Some(1.));
    assert_eq!(upper_bound(1, 2), None);
    assert_eq!(upper_bound(4097, 0), None);
    assert!((upper_bound(256, 0).unwrap() - (1. - ALPHA.powf(1. / 256.))).abs() < 1e-12);
    assert!((upper_bound(2, 1).unwrap() - (1. - ALPHA).sqrt()).abs() < 1e-12);
    assert!(upper_bound(100, 0).unwrap() > RISK_LIMIT);
    assert!(upper_bound(300, 0).unwrap() < RISK_LIMIT);
    assert!(upper_bound(300, 30).unwrap() > RISK_LIMIT);
    for k in 0..99 {
        assert!(upper_bound(100, k).unwrap() <= upper_bound(100, k + 1).unwrap());
    }
}
#[test]
fn passes_only_with_enough_independent_claimed_observations() {
    let l = [10., 0.];
    let fit = make(&l, 64, 0);
    for (n, k, passes) in [(20, 0, false), (256, 0, true), (256, 64, false)] {
        let risk = make(&l, n, k);
        let c = certify(d(1), key(8), &[0, 1], Filter::Confidence, &fit, &risk).unwrap();
        assert_eq!(c.risk().passes(), passes);
        assert_eq!(
            matches!(
                c.decide(d(1), key(8), &l, EvidenceStatus::Supported)
                    .unwrap()
                    .decision,
                Decision::Respond { .. }
            ),
            passes
        );
    }
}
#[test]
fn failed_gate_empty_selection_and_family_control() {
    let l = [0., 0.];
    let fit = make(&l, 64, 32);
    let risk = make(&l, 256, 128);
    let c = certify(d(1), key(8), &[0, 1], Filter::Confidence, &fit, &risk).unwrap();
    assert_eq!(c.risk().selected, 0);
    let c = certify(d(1), key(8), &[0, 1], Filter::FamilyOnly, &fit, &risk).unwrap();
    assert_eq!(c.risk().selected, 256);
    assert!(!c.risk().passes());
}
#[test]
fn scope_evidence_and_candidates_fail_closed() {
    let l = [10., 0., -10.];
    let f = make(&l, 64, 0);
    let r = make(&l, 256, 0);
    let c = certify(d(1), key(8), &[0, 1], Filter::Confidence, &f, &r).unwrap();
    assert!(c.risk().passes());
    assert_eq!(
        c.decide(d(2), key(8), &l, EvidenceStatus::Supported),
        Err(MetaError::BindingMismatch)
    );
    assert_eq!(
        c.decide(d(1), key(9), &l, EvidenceStatus::Supported),
        Err(MetaError::BindingMismatch)
    );
    assert_eq!(
        c.decide(d(1), key(8), &l, EvidenceStatus::Missing)
            .unwrap()
            .decision,
        Decision::Abstain
    );
    for s in [
        EvidenceStatus::Conflicting,
        EvidenceStatus::Stale,
        EvidenceStatus::Unverified,
    ] {
        assert_eq!(
            c.decide(d(1), key(8), &l, s).unwrap().decision,
            Decision::Verify
        );
    }
    assert_eq!(
        c.decide(d(1), key(8), &[0., 0., 100.], EvidenceStatus::Supported)
            .unwrap()
            .decision,
        Decision::Verify
    );
    assert_eq!(
        c.decide(d(1), key(8), &[0., f32::NAN, 0.], EvidenceStatus::Supported),
        Err(MetaError::InvalidLogits)
    );
    assert!(certify(d(1), key(8), &[1], Filter::Confidence, &f, &r).is_err());
    assert!(certify(d(1), key(8), &[0, 0], Filter::Confidence, &f, &r).is_err());
}
