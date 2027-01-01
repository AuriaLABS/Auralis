#[cfg(not(feature = "eca"))]
fn main() {
    eprintln!("experimental: requires --features eca");
}
#[cfg(feature = "eca")]
mod experiment {
    use auralis::{
        byte_bpe::ByteBpe,
        eca::{
            metacognition::{self as meta, *},
            read_context::{self, ReadMode},
            selective::{self, Filter},
            *,
        },
        model::{Config, Gpt},
        optim::Adam,
        sft::{self, Sample, SftConfig, SftWorkspace},
        tokenizer::AnyTok,
    };
    use rand::{rngs::StdRng, Rng, SeedableRng};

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

    fn target(question: u8, tool: bool, status: u8, rep: usize) -> usize {
        (if question == b'C' || question == b'R' {
            let yes = if question == b'R' && rep == 3 {
                !tool
            } else {
                tool
            };
            if yes {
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
    fn input(g: &Gpt, t: &AnyTok, b: Binding, e: &Experiment, q: u8) -> Vec<usize> {
        let p = t.encode(&format!("?{}", q as char));
        read_context::prepare(
            g,
            t,
            e,
            b,
            ReadMode::StateAndEpisode(Event::Evaluation),
            &p,
            1,
        )
        .unwrap()
        .tokens()
        .to_vec()
    }
    fn allowed(q: u8) -> Vec<usize> {
        if q == b'E' {
            vec![b'V' as usize, b'F' as usize, b'U' as usize]
        } else {
            vec![b'Y' as usize, b'N' as usize]
        }
    }
    struct Row {
        logits: Vec<f32>,
        label: usize,
        status: EvidenceStatus,
    }
    fn rows(g: &Gpt, t: &AnyTok, instance: u8, q: u8, seed: u64) -> Vec<Row> {
        let mut rng = StdRng::seed_from_u64(seed);
        (0..256)
            .map(|_| {
                let budget = loop {
                    let b = rng.gen_range(17..=60);
                    if ![24, 32, 48].contains(&b) {
                        break b;
                    }
                };
                let tool = rng.gen_bool(0.5);
                let status = if q == b'E' {
                    rng.gen_range(1..=2)
                } else {
                    rng.gen_range(0..=2)
                };
                let (b, e) = fixture(instance, budget, tool, status, rng.gen_range(3..=6));
                let p = t.encode(&format!("?{}", q as char));
                let prepared = read_context::prepare(
                    g,
                    t,
                    &e,
                    b,
                    ReadMode::StateAndEpisode(Event::Evaluation),
                    &p,
                    1,
                )
                .unwrap();
                let all = read_context::logits(g, &prepared).unwrap();
                Row {
                    logits: all[all.len() - g.cfg.vocab..].to_vec(),
                    label: target(
                        q,
                        tool,
                        status,
                        if q == b'R' && rng.gen_bool(0.25) {
                            3
                        } else {
                            0
                        },
                    ),
                    status: EvidenceStatus::Supported,
                }
            })
            .collect()
    }
    fn refs(rows: &[Row]) -> Vec<CalibrationRow<'_>> {
        rows.iter()
            .map(|r| CalibrationRow {
                logits: &r.logits,
                target: r.label,
            })
            .collect()
    }
    #[derive(Default)]
    struct Metrics {
        n: usize,
        correct: usize,
        respond: usize,
        errors: usize,
        brier: f64,
        bins: [(usize, f64, usize); 10],
    }
    impl Metrics {
        fn record(&mut self, est: Estimate, label: usize, respond: bool) {
            let hit = est.prediction == label;
            self.n += 1;
            self.correct += usize::from(hit);
            self.respond += usize::from(respond);
            self.errors += usize::from(respond && !hit);
            self.brier += (est.probability - f64::from(u8::from(hit))).powi(2);
            let bin = ((est.probability * 10.).floor() as usize).min(9);
            self.bins[bin].0 += 1;
            self.bins[bin].1 += est.probability;
            self.bins[bin].2 += usize::from(hit);
        }
        fn ece(&self) -> f64 {
            self.bins
                .iter()
                .map(|&(n, p, c)| if n == 0 { 0. } else { (p - c as f64).abs() })
                .sum::<f64>()
                / self.n as f64
        }
        fn print(&self, seed: u64, mode: &str, temp: f64) {
            let risk = if self.respond == 0 {
                f64::NAN
            } else {
                self.errors as f64 / self.respond as f64
            };
            println!(
                "{seed},{mode},{temp:.3},{},{},{},{},{:.6},{:.6},{:.6},{risk:.6}",
                self.n,
                self.correct,
                self.respond,
                self.errors,
                self.brier / self.n as f64,
                self.ece(),
                self.respond as f64 / self.n as f64
            );
        }
    }
    pub fn run() {
        let t = AnyTok::ByteBpe(ByteBpe::fit("fixture", 0, 1));
        println!(
            "seed,mode,temperature,n,correct,responded,errors_on_responded,brier,ece,coverage,risk"
        );
        for seed in [61, 73, 89] {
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
                            for q in [b'C', b'E', b'R'] {
                                for rep in 0..if q == b'R' { 4 } else { 1 } {
                                    let mut tokens = input(&g, &t, b, &e, q);
                                    let mut weights = vec![0.; tokens.len()];
                                    tokens.push(target(q, tool, status, rep));
                                    weights.push(1.);
                                    train.push(Sample { tokens, weights });
                                }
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
            for _ in 0..900 {
                sft::step(&mut g, &mut adam, &train, cfg, &mut ws).unwrap();
            }
            let after = sft::eval_loss(&g, &train);
            let params = g.collect_params();
            let (_, state) = fixture(2, 18, false, 1, 3);
            // Digests are synthetic; frozen parameters verified below.
            let key = CalibrationKey::from_state(state.state().unwrap());
            let qs = [b'C', b'E', b'R'];
            let fit_sets = qs.map(|q| rows(&g, &t, 2, q, seed * 10000 + q as u64));
            let all_fit: Vec<_> = fit_sets.iter().flat_map(|rs| refs(rs)).collect();
            let global = meta::fit(key, &all_fit).unwrap();
            let mut aggregate: [Metrics; 5] = Default::default();
            let mut interventions = 0;
            let mut violations = 0;
            for (i, q) in qs.into_iter().enumerate() {
                let fit = refs(&fit_sets[i]);
                let risk_rows = rows(&g, &t, 3, q, seed * 10000 + 1000 + q as u64);
                let risk = refs(&risk_rows);
                let test = rows(&g, &t, 4, q, seed * 10000 + 2000 + q as u64);
                let a = allowed(q);
                let family = d(q);
                let local = meta::fit(key, &fit).unwrap();
                let cert =
                    selective::certify(family, key, &a, Filter::Confidence, &fit, &risk).unwrap();
                let control =
                    selective::certify(family, key, &a, Filter::FamilyOnly, &fit, &risk).unwrap();
                eprintln!("CERT seed={seed} family={} temp={:.3} confidence={:?} pass={} family_only={:?} pass={}", q as char, local.temperature(),cert.risk(),cert.risk().passes(),control.risk(),control.risk().passes());
                let mut metrics: [Metrics; 5] = Default::default();
                for r in &test {
                    let raw = meta::estimate_raw(&r.logits).unwrap();
                    let global_r = meta::decide(global, key, &r.logits, r.status, &a, 0.8).unwrap();
                    let local_r = meta::decide(local, key, &r.logits, r.status, &a, 0.8).unwrap();
                    let cert_r = cert.decide(family, key, &r.logits, r.status).unwrap();
                    let control_r = control.decide(family, key, &r.logits, r.status).unwrap();
                    let vals = [
                        (raw, true),
                        (
                            global_r.estimate,
                            matches!(global_r.decision, Decision::Respond { .. }),
                        ),
                        (
                            local_r.estimate,
                            matches!(local_r.decision, Decision::Respond { .. }),
                        ),
                        (
                            cert_r.estimate,
                            matches!(cert_r.decision, Decision::Respond { .. }),
                        ),
                        (
                            control_r.estimate,
                            matches!(control_r.decision, Decision::Respond { .. }),
                        ),
                    ];
                    for (j, (est, resp)) in vals.into_iter().enumerate() {
                        metrics[j].record(est, r.label, resp);
                        aggregate[j].record(est, r.label, resp);
                        if j >= 3 && resp && !a.contains(&est.prediction) {
                            violations += 1;
                        }
                    }
                    for status in [
                        EvidenceStatus::Missing,
                        EvidenceStatus::Conflicting,
                        EvidenceStatus::Stale,
                        EvidenceStatus::Unverified,
                    ] {
                        for filter in [&cert, &control] {
                            interventions += 1;
                            let result = filter.decide(family, key, &r.logits, status).unwrap();
                            let expected = if status == EvidenceStatus::Missing {
                                Decision::Abstain
                            } else {
                                Decision::Verify
                            };
                            if result.decision != expected {
                                violations += 1;
                            }
                        }
                    }
                }
                for (j, name) in ["always", "global", "family", "certified", "family_only"]
                    .into_iter()
                    .enumerate()
                {
                    metrics[j].print(
                        seed,
                        &format!("{name}_{}", q as char),
                        if j == 0 {
                            1.0
                        } else if j == 1 {
                            global.temperature()
                        } else {
                            local.temperature()
                        },
                    );
                }
            }
            for (j, name) in ["always", "global", "family", "certified", "family_only"]
                .into_iter()
                .enumerate()
            {
                aggregate[j].print(
                    seed,
                    name,
                    if j == 0 {
                        1.0
                    } else if j == 1 {
                        global.temperature()
                    } else {
                        f64::NAN
                    },
                );
            }
            assert_eq!(params, g.collect_params());
            eprintln!("seed={seed} params={} train={} loss_before={before:.6} loss_after={after:.6} interventions={interventions} violations={violations}",params.len(),train.len());
        }
    }
}
#[cfg(feature = "eca")]
fn main() {
    experiment::run();
}
