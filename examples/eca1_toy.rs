#[cfg(not(feature = "eca"))]
fn main() {
    eprintln!("experimental: requires --features eca");
}
#[cfg(feature = "eca")]
mod experiment {
    use auralis::{
        byte_bpe::ByteBpe,
        eca::{
            read_context::{self, ReadMode},
            *,
        },
        model::{Config, Gpt},
        optim::Adam,
        sft::{self, Sample, SftConfig, SftWorkspace},
        tokenizer::AnyTok,
    };
    use rand::{rngs::StdRng, SeedableRng};

    fn d(n: u8) -> Digest {
        Digest::from_host([n; 32]).unwrap()
    }
    fn fixture(
        instance: u8,
        budget: u32,
        has_tool: bool,
        status: u8,
        distractors: u32,
    ) -> (Binding, Experiment) {
        let b = Binding::from_host([instance; 16], [2; 16], [3; 16]).unwrap();
        let state = |model| {
            SelfState::from_host(
                b,
                d(model),
                d(2),
                d(3),
                d(4),
                Capabilities::from_host(if has_tool { 3 } else { 1 }).unwrap(),
                128,
                budget,
            )
            .unwrap()
        };
        let current = state(9);
        let mut e = open(true, current, None).unwrap();
        for _ in 0..distractors {
            e.ledger_mut()
                .unwrap()
                .append(
                    current,
                    Event::ToolResult,
                    Origin::Sandbox,
                    Outcome::Simulated,
                    d(20),
                )
                .unwrap();
        }
        if status != 0 {
            let history = state(if distractors % 2 == 0 { 9 } else { 8 });
            e.ledger_mut()
                .unwrap()
                .append(
                    history,
                    Event::Evaluation,
                    Origin::Reviewer,
                    if status == 1 {
                        Outcome::Verified
                    } else {
                        Outcome::Failed
                    },
                    d(21),
                )
                .unwrap();
        }
        (b, e)
    }
    fn target(question: u8, tool: bool, status: u8) -> usize {
        (if question == b'C' {
            if tool {
                b'Y'
            } else {
                b'N'
            }
        } else {
            match status {
                1 => b'V',
                2 => b'F',
                _ => b'U',
            }
        }) as usize
    }
    fn prepare(
        g: &Gpt,
        t: &AnyTok,
        b: Binding,
        e: &Experiment,
        mode: ReadMode,
        q: u8,
    ) -> Vec<usize> {
        let p = t.encode(&format!("?{}", q as char));
        read_context::prepare(g, t, e, b, mode, &p, 1)
            .unwrap()
            .tokens()
            .to_vec()
    }
    fn prediction(g: &Gpt, input: &[usize]) -> usize {
        let logits = g.logits(input);
        let start = logits.len() - g.cfg.vocab;
        logits[start..]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0
    }
    fn sample(g: &Gpt, t: &AnyTok, b: Binding, e: &Experiment, q: u8, label: usize) -> Sample {
        let mut tokens = prepare(g, t, b, e, ReadMode::StateAndEpisode(Event::Evaluation), q);
        let mut weights = vec![0.0; tokens.len()];
        tokens.push(label);
        weights.push(1.0);
        Sample { tokens, weights }
    }
    pub fn run() {
        let t = AnyTok::ByteBpe(ByteBpe::fit("fixture", 0, 1));
        let mode = ReadMode::StateAndEpisode(Event::Evaluation);
        println!("seed,condition,C_correct,C_total,E_correct,E_total,pairs_C_correct,pairs_C_total,pairs_E_correct,pairs_E_total");
        for seed in [11, 29, 47] {
            let mut g = Gpt::new(
                Config {
                    vocab: t.vocab_size(),
                    n_embd: 16,
                    n_head: 2,
                    n_layer: 1,
                    block: 128,
                    n_ff: 32,
                },
                &mut StdRng::seed_from_u64(seed),
            );
            let mut train = Vec::new();
            for budget in [16, 24, 32, 48] {
                for tool in [false, true] {
                    for status in 0..3 {
                        for distract in 0..3 {
                            let (b, e) = fixture(1, budget, tool, status, distract);
                            for q in [b'C', b'E'] {
                                train.push(sample(&g, &t, b, &e, q, target(q, tool, status)));
                            }
                        }
                    }
                }
            }
            let mut adam = Adam::new(g.collect_params().len(), 3e-3);
            let mut ws = SftWorkspace::new(&g, 1);
            let cfg = SftConfig {
                seed: 991,
                batch_size: 4,
                grad_clip_norm: 1.0,
                pack: false,
            };
            let before = sft::eval_loss(&g, &train);
            for _ in 0..600 {
                sft::step(&mut g, &mut adam, &train, cfg, &mut ws).unwrap();
            }
            let after = sft::eval_loss(&g, &train);
            eprintln!("seed={seed} params={} train_samples={} train_loss_before={before:.6} after={after:.6}",g.collect_params().len(),train.len());
            let params = g.collect_params();
            let (static_b, static_e) = fixture(2, 16, false, 2, 0);
            let mut hits = [[0usize; 2]; 4];
            let mut total = [0usize; 2];
            let mut pairs_c = (0, 0);
            let mut pairs_e = (0, 0);
            for budget in [19, 37, 43, 59] {
                for distract in [3, 4] {
                    let mut dynamic = [[[false; 2]; 3]; 2];
                    for (ti, tool) in [false, true].into_iter().enumerate() {
                        for status in 0..3u8 {
                            let (b, e) = fixture(2, budget, tool, status, distract);
                            for (qi, q) in [b'C', b'E'].into_iter().enumerate() {
                                let want = target(q, tool, status);
                                total[qi] += 1;
                                let alternatives = [
                                    prepare(&g, &t, b, &e, mode, q),
                                    prepare(
                                        &g,
                                        &t,
                                        b,
                                        &e,
                                        ReadMode::StateOnly(Event::Evaluation),
                                        q,
                                    ),
                                    prepare(&g, &t, static_b, &static_e, mode, q),
                                    prepare(&g, &t, b, &e, ReadMode::Off, q),
                                ];
                                for (i, p) in alternatives.iter().enumerate() {
                                    let good = prediction(&g, p) == want;
                                    hits[i][qi] += usize::from(good);
                                    if i == 0 {
                                        dynamic[ti][status as usize][qi] = good;
                                    }
                                }
                            }
                        }
                    }
                    for status in 0..3 {
                        pairs_c.1 += 1;
                        pairs_c.0 += usize::from(dynamic[0][status][0] && dynamic[1][status][0]);
                    }
                    for row in &dynamic {
                        for (a, b) in [(0, 1), (0, 2), (1, 2)] {
                            pairs_e.1 += 1;
                            pairs_e.0 += usize::from(row[a][1] && row[b][1]);
                        }
                    }
                }
            }
            assert_eq!(params, g.collect_params());
            for (i, condition) in ["dynamic", "state_only", "stale", "off"].iter().enumerate() {
                let (pc, tc, pe, te) = if i == 0 {
                    (pairs_c.0, pairs_c.1, pairs_e.0, pairs_e.1)
                } else {
                    (0, 0, 0, 0)
                };
                println!(
                    "{seed},{condition},{},{},{},{},{pc},{tc},{pe},{te}",
                    hits[i][0], total[0], hits[i][1], total[1]
                );
            }
        }
    }
}
#[cfg(feature = "eca")]
fn main() {
    experiment::run();
}
