#![cfg(feature = "eca")]
use auralis::{
    byte_bpe::ByteBpe,
    eca::{
        read_context::{self, ReadError, ReadMode},
        *,
    },
    model::{Config, Gpt},
    tokenizer::{AnyTok, CharTokenizer},
};
use rand::{rngs::StdRng, SeedableRng};

fn d(n: u8) -> Digest {
    Digest::from_host([n; 32]).unwrap()
}
fn b(owner: u8) -> Binding {
    Binding::from_host([11; 16], [12; 16], [owner; 16]).unwrap()
}
fn s(binding: Binding, model: u8, bits: u8, budget: u32, context: u32) -> SelfState {
    SelfState::from_host(
        binding,
        d(model),
        d(2),
        d(3),
        d(4),
        Capabilities::from_host(bits).unwrap(),
        context,
        budget,
    )
    .unwrap()
}
fn tok() -> AnyTok {
    AnyTok::ByteBpe(ByteBpe::fit("fixture", 0, 1))
}
fn net(t: &AnyTok) -> Gpt {
    Gpt::new(
        Config {
            vocab: t.vocab_size(),
            n_embd: 16,
            n_head: 2,
            n_layer: 1,
            block: 128,
            n_ff: 32,
        },
        &mut StdRng::seed_from_u64(7),
    )
}
fn e() -> Experiment {
    let state = s(b(3), 9, 3, 32, 128);
    let mut exp = open(true, state, None).unwrap();
    exp.ledger_mut()
        .unwrap()
        .append(
            s(b(3), 8, 3, 32, 128),
            Event::Evaluation,
            Origin::Reviewer,
            Outcome::Verified,
            d(20),
        )
        .unwrap();
    exp
}
#[test]
fn off_is_bit_exact_and_ignores_disabled_or_wrong_scope() {
    let t = tok();
    let g = net(&t);
    let p = t.encode("?C");
    let before = g.collect_params();
    for exp in [Experiment::Disabled, e()] {
        let v = read_context::prepare(&g, &t, &exp, b(9), ReadMode::Off, &p, 1).unwrap();
        assert_eq!(v.prefix_len(), 0);
        assert_eq!(v.tokens(), p);
        assert!(std::ptr::eq(v.tokens().as_ptr(), p.as_ptr()));
        let actual = read_context::logits(&g, &v).unwrap();
        assert!(actual
            .iter()
            .zip(g.logits(&p))
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    assert_eq!(before, g.collect_params());
}
#[test]
fn active_requires_correct_scope_even_state_only() {
    let t = tok();
    let g = net(&t);
    let p = t.encode("?C");
    assert_eq!(
        read_context::prepare(
            &g,
            &t,
            &e(),
            b(9),
            ReadMode::StateOnly(Event::Evaluation),
            &p,
            1
        ),
        Err(ReadError::Scope)
    );
    assert_eq!(
        read_context::prepare(
            &g,
            &t,
            &Experiment::Disabled,
            b(3),
            ReadMode::StateOnly(Event::Evaluation),
            &p,
            1
        ),
        Err(ReadError::Disabled)
    );
    let inconsistent = Experiment::Enabled {
        state: s(b(3), 9, 3, 32, 128),
        ledger: Ledger::new(b(9)),
    };
    assert_eq!(
        read_context::prepare(
            &g,
            &t,
            &inconsistent,
            b(3),
            ReadMode::StateOnly(Event::Evaluation),
            &p,
            1
        ),
        Err(ReadError::Scope)
    );
}
#[test]
fn evidence_is_minimal_read_only_and_marks_historical_model() {
    let t = tok();
    let g = net(&t);
    let p = t.encode("?E");
    let exp = e();
    let snapshot = exp.clone();
    let weights = g.collect_params();
    let v = read_context::prepare(
        &g,
        &t,
        &exp,
        b(3),
        ReadMode::StateAndEpisode(Event::Evaluation),
        &p,
        1,
    )
    .unwrap();
    let prefix = t.decode(&v.tokens()[..v.prefix_len()]);
    assert_eq!(
        prefix,
        "\nECA1 C=3 B=0000032 T=0000128 E=3 O=3 R=3 H=0 I=0001\n"
    );
    assert_eq!(&v.tokens()[v.prefix_len()..], p);
    let logits = read_context::logits(&g, &v).unwrap();
    assert_eq!(logits.len(), v.tokens().len() * g.cfg.vocab);
    assert!(logits.iter().all(|l| l.is_finite()));
    assert_eq!(exp, snapshot);
    assert_eq!(g.collect_params(), weights);
}
#[test]
fn missing_and_ablated_evidence_are_explicit() {
    let t = tok();
    let g = net(&t);
    let p = t.encode("?E");
    let exp = e();
    for mode in [
        ReadMode::StateOnly(Event::Evaluation),
        ReadMode::StateAndEpisode(Event::ToolResult),
    ] {
        let v = read_context::prepare(&g, &t, &exp, b(3), mode, &p, 1).unwrap();
        let prefix = t.decode(&v.tokens()[..v.prefix_len()]);
        assert!(prefix.contains("O=0 R=0 H=0 I=0000"));
    }
}
#[test]
fn exact_budget_and_context_overflow_fail_closed() {
    let t = tok();
    let g = net(&t);
    let exp = e();
    let short = t.encode("?E");
    let mode = ReadMode::StateOnly(Event::Evaluation);
    let v = read_context::prepare(&g, &t, &exp, b(3), mode, &short, 1).unwrap();
    let p = vec![b'x' as usize; 128 - v.prefix_len() - 1];
    assert!(read_context::prepare(&g, &t, &exp, b(3), mode, &p, 1).is_ok());
    assert_eq!(
        read_context::prepare(&g, &t, &exp, b(3), mode, &p, 2),
        Err(ReadError::Budget)
    );
    assert_eq!(
        read_context::prepare(&g, &t, &exp, b(3), mode, &short, 33),
        Err(ReadError::Budget)
    );
    assert_eq!(
        read_context::prepare(&g, &t, &exp, b(3), ReadMode::Off, &short, usize::MAX),
        Err(ReadError::Budget)
    );
    let bad = open(true, s(b(3), 9, 3, 32, 127), None).unwrap();
    assert_eq!(
        read_context::prepare(&g, &t, &bad, b(3), mode, &short, 1),
        Err(ReadError::ContextMismatch)
    );
}
#[test]
fn bad_prompt_and_lossy_tokenizer_are_rejected() {
    let t = tok();
    let g = net(&t);
    let exp = e();
    let mode = ReadMode::StateOnly(Event::Evaluation);
    assert_eq!(
        read_context::prepare(&g, &t, &exp, b(3), mode, &[], 1),
        Err(ReadError::InvalidPrompt)
    );
    assert_eq!(
        read_context::prepare(&g, &t, &exp, b(3), mode, &[256], 1),
        Err(ReadError::InvalidPrompt)
    );
    let bad = AnyTok::Char(CharTokenizer::fit("abc"));
    assert_eq!(
        read_context::prepare(&g, &bad, &exp, b(3), mode, &[0], 1),
        Err(ReadError::TokenizerMismatch)
    );
    let bad_model = net(&bad);
    assert_eq!(
        read_context::prepare(&bad_model, &bad, &exp, b(3), mode, &[0], 1),
        Err(ReadError::TokenizerMismatch)
    );
}
#[test]
fn prepared_sequence_revalidated_for_different_model() {
    let t = tok();
    let g = net(&t);
    let p = t.encode("?E");
    let exp = e();
    let v = read_context::prepare(
        &g,
        &t,
        &exp,
        b(3),
        ReadMode::StateAndEpisode(Event::Evaluation),
        &p,
        1,
    )
    .unwrap();
    let mut short = net(&t);
    short.cfg.block = 1;
    assert_eq!(
        read_context::logits(&short, &v),
        Err(ReadError::InvalidPrompt)
    );
}
