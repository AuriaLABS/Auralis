//! D1: the collectives over real TCP links (Noise XX) give the same bits as
//! the mock transport, and the handshake turns away whoever should not join.
#![cfg(feature = "net")]

use auralis::collectives::{run_mock, Communicator, ReduceOp, Transport, COORDINATOR};
use auralis::net::{NetConfig, NodeKey, TcpTransport};
use std::net::TcpListener;
use std::time::Duration;

fn cfg(world: usize) -> NetConfig {
    NetConfig { world, fingerprint: "run-1234".into(), timeout: Duration::from_secs(20) }
}

/// The same program on every rank: every collective, with a buffer large
/// enough to take several encrypted chunks.
fn program<T: Transport>(c: &mut Communicator<T>) -> Vec<Vec<f32>> {
    let r = c.rank() as f32;
    let world = c.world();
    let mut out = Vec::new();
    let mut big: Vec<f32> = (0..300_000).map(|i| (i as f32 * 0.37 + r).sin()).collect();
    c.all_reduce(&mut big, ReduceOp::Sum).unwrap();
    out.push(big);
    let mut b = vec![r + 0.5; 7];
    c.broadcast(&mut b, 1).unwrap();
    out.push(b);
    let mut m = vec![r, -r, r * 0.25];
    c.all_reduce(&mut m, ReduceOp::Max).unwrap();
    out.push(m);
    out.push(c.all_gather(&[r, r * r]).unwrap());
    let input: Vec<f32> = (0..2 * world).map(|i| i as f32 + r * 10.0).collect();
    out.push(c.reduce_scatter(&input, ReduceOp::Sum).unwrap());
    c.barrier().unwrap();
    out
}

#[test]
fn tcp_collectives_match_the_mock_transport_bit_for_bit() {
    let world = 4;
    let keys: Vec<NodeKey> = (0..world).map(|_| NodeKey::generate().unwrap()).collect();
    let authorized: Vec<[u8; 32]> = keys.iter().map(NodeKey::public).collect();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let coord_pub = keys[COORDINATOR].public();
    let results: Vec<Vec<Vec<f32>>> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for rank in 1..world {
            let key = keys[rank].clone();
            handles.push(s.spawn(move || {
                let t = TcpTransport::participant(addr, rank, &key, &coord_pub, &cfg(world)).unwrap();
                let mut c = Communicator::new(t, Duration::from_secs(20)).unwrap();
                (rank, program(&mut c))
            }));
        }
        let t = TcpTransport::coordinator(&listener, &keys[0], &authorized, &cfg(world)).unwrap();
        let mut c = Communicator::new(t, Duration::from_secs(20)).unwrap();
        let mut all = vec![(0, program(&mut c))];
        all.extend(handles.into_iter().map(|h| h.join().unwrap()));
        all.sort_by_key(|e| e.0);
        all.into_iter().map(|e| e.1).collect()
    });
    let mock = run_mock(world, Duration::from_secs(20), &[], program).unwrap();
    assert_eq!(results.len(), mock.len());
    for (rank, (net, sim)) in results.iter().zip(&mock).enumerate() {
        for (i, (a, b)) in net.iter().zip(sim).enumerate() {
            assert_eq!(a.len(), b.len(), "rank {rank}, operación {i}");
            assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()), "rank {rank}, operación {i}");
        }
    }
}

#[test]
fn handshake_turns_away_wrong_keys_ranks_and_runs() {
    let world = 2;
    let coord = NodeKey::generate().unwrap();
    let good = NodeKey::generate().unwrap();
    let intruder = NodeKey::generate().unwrap();
    let authorized = vec![coord.public(), good.public()];
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let coord_pub = coord.public();
    std::thread::scope(|s| {
        let server = s.spawn(|| TcpTransport::coordinator(&listener, &coord, &authorized, &cfg(world)));
        // An unauthorized key, a different run and an impostor coordinator
        // key are refused, with the reason; the coordinator keeps waiting.
        let e = TcpTransport::participant(addr, 1, &intruder, &coord_pub, &cfg(world)).unwrap_err();
        assert!(e.to_string().contains("no está autorizada"), "{e}");
        let other = NetConfig { fingerprint: "otra".into(), ..cfg(world) };
        let e = TcpTransport::participant(addr, 1, &good, &coord_pub, &other).unwrap_err();
        assert!(e.to_string().contains("otra ejecución") || e.to_string().contains("huella"), "{e}");
        let e = TcpTransport::participant(addr, 1, &good, &intruder.public(), &cfg(world)).unwrap_err();
        assert!(e.to_string().contains("clave esperada"), "{e}");
        // Then the right node joins and the link works.
        let t = TcpTransport::participant(addr, 1, &good, &coord_pub, &cfg(world)).unwrap();
        let server = server.join().unwrap().unwrap();
        let p = s.spawn(move || {
            let mut c = Communicator::new(t, Duration::from_secs(10)).unwrap();
            let mut v = vec![2.0f32];
            c.all_reduce(&mut v, ReduceOp::Sum).unwrap();
            v
        });
        let mut c = Communicator::new(server, Duration::from_secs(10)).unwrap();
        let mut v = vec![1.0f32];
        c.all_reduce(&mut v, ReduceOp::Sum).unwrap();
        assert_eq!(v, vec![3.0]);
        assert_eq!(p.join().unwrap(), vec![3.0]);
    });
}

#[test]
fn coordinator_gives_up_when_a_rank_never_comes() {
    let keys: Vec<NodeKey> = (0..3).map(|_| NodeKey::generate().unwrap()).collect();
    let authorized: Vec<[u8; 32]> = keys.iter().map(NodeKey::public).collect();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let short = NetConfig { timeout: Duration::from_millis(800), ..cfg(3) };
    let coord_pub = keys[0].public();
    std::thread::scope(|s| {
        let k1 = keys[1].clone();
        let short2 = short.clone();
        let p = s.spawn(move || TcpTransport::participant(addr, 1, &k1, &coord_pub, &short2));
        let e = TcpTransport::coordinator(&listener, &keys[0], &authorized, &short).err().expect("rank 2 never joins");
        assert!(e.to_string().contains("[2]"), "{e}");
        let _ = p.join();
    });
}

/// D1: data-parallel training over TCP, one microbatch per rank, gives the
/// parameters of training on one machine, bit for bit, on every rank.
#[test]
fn data_parallel_training_over_tcp_is_bitwise_identical_to_one_machine() {
    use auralis::data_parallel::train_step_data_parallel;
    use auralis::model::{Config, Gpt};
    use auralis::optim::Adam;
    use auralis::training::{train_step, TrainConfig, TrainWorkspace};
    use rand::{rngs::StdRng, SeedableRng};

    let world = 3;
    let model = Gpt::new(Config { vocab: 9, n_embd: 16, n_head: 2, n_layer: 2, block: 8, n_ff: 32 }, &mut StdRng::seed_from_u64(7));
    let tokens: Vec<usize> = (0..400).map(|i| (i * 5 + i / 7) % 9).collect();
    let cfg = TrainConfig { seed: 690, batch_size: 3, gradient_accumulation_steps: world, grad_clip_norm: 1.0 };
    let steps = 5u64;
    let n = model.collect_params().len();

    let mut single = model.clone();
    let mut adam = Adam::new(n, 3e-3);
    let mut grads = vec![0.0f32; n];
    for s in 0..steps {
        train_step(&mut single, &mut adam, &tokens, cfg, s, &mut grads).unwrap();
    }
    let want: Vec<u32> = single.collect_params().iter().map(|x| x.to_bits()).collect();

    let keys: Vec<NodeKey> = (0..world).map(|_| NodeKey::generate().unwrap()).collect();
    let authorized: Vec<[u8; 32]> = keys.iter().map(NodeKey::public).collect();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let coord_pub = keys[0].public();
    let train = |transport: TcpTransport| {
        let mut comm = Communicator::new(transport, Duration::from_secs(30)).unwrap();
        let mut gpt = model.clone();
        let mut adam = Adam::new(n, 3e-3);
        let mut grads = vec![0.0f32; n];
        let mut ws = TrainWorkspace::with_threads(&gpt, 1);
        for s in 0..steps {
            train_step_data_parallel(&mut comm, &mut gpt, &mut adam, &tokens, cfg, s, &mut grads, &mut ws).unwrap();
        }
        gpt.collect_params().iter().map(|x| x.to_bits()).collect::<Vec<u32>>()
    };
    let got: Vec<Vec<u32>> = std::thread::scope(|s| {
        let handles: Vec<_> = (1..world)
            .map(|rank| {
                let key = keys[rank].clone();
                let train = &train;
                s.spawn(move || train(TcpTransport::participant(addr, rank, &key, &coord_pub, &cfg_net(world)).unwrap()))
            })
            .collect();
        let mut out = vec![train(TcpTransport::coordinator(&listener, &keys[0], &authorized, &cfg_net(world)).unwrap())];
        out.extend(handles.into_iter().map(|h| h.join().unwrap()));
        out
    });
    for (rank, params) in got.iter().enumerate() {
        assert!(params == &want, "rank {rank}: parámetros distintos de una sola máquina");
    }
}

fn cfg_net(world: usize) -> NetConfig {
    cfg(world)
}
