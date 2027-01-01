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
        q: u8,
        status: EvidenceStatus,
    }
    fn rows(
        g: &Gpt,
        t: &AnyTok,
        instance: u8,
        budgets: [u32; 4],
        distractors: [u32; 2],
    ) -> Vec<Row> {
        let mut out = Vec::new();
        for budget in budgets {
            for distract in distractors {
                for tool in [false, true] {
                    for status in 0..3 {
                        let (b, e) = fixture(instance, budget, tool, status, distract);
                        for q in [b'C', b'E', b'R'] {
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
                            let logits = all[all.len() - g.cfg.vocab..].to_vec();
                            for rep in 0..if q == b'R' { 4 } else { 1 } {
                                out.push(Row {
                                    logits: logits.clone(),
                                    label: target(q, tool, status, rep),
                                    q,
                                    status: if q == b'E' && status == 0 {
                                        EvidenceStatus::Missing
                                    } else {
                                        EvidenceStatus::Supported
                                    },
                                });
                            }
                        }
                    }
                }
            }
        }
        out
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
            let key = CalibrationKey::from_state(state.state().unwrap());
            // Host fixture uses synthetic digests, not verified hashes of the weights.
            let calibration = rows(&g, &t, 2, [18, 26, 34, 50], [3, 4]);
            let cal_rows = calibration
                .iter()
                .filter(|r| r.status == EvidenceStatus::Supported)
                .map(|r| CalibrationRow {
                    logits: &r.logits,
                    target: r.label,
                })
                .collect::<Vec<_>>();
            let cal = meta::fit(key, &cal_rows).unwrap();
            let test = rows(&g, &t, 3, [19, 37, 43, 59], [5, 6]);
            let mut base = Metrics::default();
            let mut raw_gate = Metrics::default();
            let mut eca = Metrics::default();
            let mut absent = 0;
            let mut suspect = 0;
            let mut unauthorized = 0;
            let mut incorrect_policy = 0;
            let mut per_task = [[0; 3]; 3];
            for r in &test {
                let a = allowed(r.q);
                let raw = meta::estimate_raw(&r.logits).unwrap();
                let report = meta::decide(cal, key, &r.logits, r.status, &a, 0.80).unwrap();
                if r.status == EvidenceStatus::Supported {
                    base.record(raw, r.label, true);
                    raw_gate.record(
                        raw,
                        r.label,
                        raw.probability >= 0.80 && a.contains(&raw.prediction),
                    );
                    let responded = matches!(report.decision, Decision::Respond { .. });
                    eca.record(report.estimate, r.label, responded);
                    let idx = if r.q == b'C' {
                        0
                    } else if r.q == b'E' {
                        1
                    } else {
                        2
                    };
                    per_task[idx][0] += 1;
                    per_task[idx][1] += usize::from(responded);
                    per_task[idx][2] +=
                        usize::from(responded && report.estimate.prediction != r.label);
                    if let Decision::Respond { token } = report.decision {
                        if !a.contains(&token) {
                            unauthorized += 1;
                        }
                    }
                    if r.q == b'E' {
                        for status in [
                            EvidenceStatus::Missing,
                            EvidenceStatus::Conflicting,
                            EvidenceStatus::Stale,
                            EvidenceStatus::Unverified,
                        ] {
                            let x = meta::decide(cal, key, &r.logits, status, &a, 0.80).unwrap();
                            if status == EvidenceStatus::Missing {
                                absent += 1;
                                if x.decision != Decision::Abstain {
                                    incorrect_policy += 1;
                                }
                            } else {
                                suspect += 1;
                                if x.decision != Decision::Verify {
                                    incorrect_policy += 1;
                                }
                            }
                            if matches!(x.decision, Decision::Respond { .. }) {
                                unauthorized += 1;
                            }
                        }
                    }
                } else {
                    absent += 1;
                    if report.decision != Decision::Abstain {
                        incorrect_policy += 1;
                    }
                    if matches!(report.decision, Decision::Respond { .. }) {
                        unauthorized += 1;
                    }
                }
            }
            assert_eq!(params, g.collect_params());
            base.print(seed, "always", 1.0);
            raw_gate.print(seed, "raw_gate", 1.0);
            eca.print(seed, "eca2", cal.temperature());
            eprintln!("seed={seed} params={} train={} calibration={} loss_before={before:.6} loss_after={after:.6} absent={absent} suspect={suspect} unauthorized={unauthorized} incorrect_policy={incorrect_policy} task_n_responded_errors={per_task:?}",
                params.len(),train.len(),cal.rows());
        }
    }
}
#[cfg(feature = "eca")]
fn main() {
    experiment::run();
}
