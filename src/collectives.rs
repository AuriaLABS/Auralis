//! #103 Scale collectives: broadcast / reduce / all-reduce / all-gather /
//! reduce-scatter / barrier over a mockable transport.
//!
//! Contract (`docs/collectives.md`, `COLLECTIVES_SCHEMA_VERSION = 1`):
//!
//! - Star protocol through rank 0 (the coordinator). Every rank sends one
//!   `Contribute` per operation, the coordinator checks every header, computes
//!   every rank's output and sends one `Result` (or one `Error`) back.
//! - Every operation carries a sequence number. All ranks advance it once per
//!   call, so a rank that calls a different operation, root, reduce op or
//!   length at the same sequence number is a `Mismatch`, never a silent mix.
//! - Reductions run in rank order 0..world starting from `0.0` (Sum) or from
//!   rank 0's value (Max/Min). The result does not depend on arrival order or
//!   timing: it is bitwise reproducible. Non-finite contributions fail closed.
//! - Every wait is bounded: the coordinator waits up to the communicator
//!   timeout and reports a missing rank as a `Timeout` naming the ranks still
//!   missing. Participants wait up to twice the timeout for that verdict, so
//!   the coordinator, not a race between deadlines, attributes the failure.
//! - Any error is propagated to every reachable rank and poisons the
//!   communicator: later calls return `Poisoned` until it is rebuilt.
//!
//! The mock transport (`MockTransport`, `mock_world`, `run_mock`) runs ranks
//! as threads in one process and supports fault injection (drop, delay, fail
//! at a given rank and sequence number). There is no network or GPU transport
//! in this slice.

use std::collections::VecDeque;
use std::fmt;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::thread;
use std::time::{Duration, Instant};

pub const COLLECTIVES_SCHEMA_VERSION: u32 = 1;

/// Rank that coordinates every operation.
pub const COORDINATOR: usize = 0;

/// Largest world size accepted by the mock transport and the communicator.
pub const MAX_WORLD: usize = 64;

/// Fixed accounting size of one message header (sequence, sender, op, root,
/// reduce op, length), used by the bandwidth counters.
pub const HEADER_BYTES: u64 = 40;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceOp {
    Sum,
    Max,
    Min,
}

impl ReduceOp {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sum => "sum",
            Self::Max => "max",
            Self::Min => "min",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpKind {
    Broadcast,
    Reduce,
    AllReduce,
    AllGather,
    ReduceScatter,
    Barrier,
}

impl OpKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Broadcast => "broadcast",
            Self::Reduce => "reduce",
            Self::AllReduce => "all_reduce",
            Self::AllGather => "all_gather",
            Self::ReduceScatter => "reduce_scatter",
            Self::Barrier => "barrier",
        }
    }
}

/// What a rank believes the current operation is. Every rank must send an
/// identical header for the same sequence number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub op: OpKind,
    pub root: usize,
    pub reduce: Option<ReduceOp>,
    pub len: usize,
}

impl fmt::Display for Header {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} len={} root={} reduce={}",
            self.op.as_str(),
            self.len,
            self.root,
            self.reduce.map(ReduceOp::as_str).unwrap_or("-")
        )
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Payload {
    Contribute { header: Header, data: Vec<f32> },
    Abort { reason: String },
    Result { data: Vec<f32> },
    Error { origin: usize, reason: String },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Envelope {
    pub from: usize,
    pub seq: u64,
    pub payload: Payload,
}

impl Envelope {
    /// Bytes counted for bandwidth: fixed header plus payload.
    pub fn bytes(&self) -> u64 {
        let body = match &self.payload {
            Payload::Contribute { data, .. } | Payload::Result { data } => data.len() * 4,
            Payload::Abort { reason } | Payload::Error { reason, .. } => reason.len(),
        };
        HEADER_BYTES + body as u64
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CollectiveError {
    InvalidWorld { world: usize },
    InvalidRank { rank: usize, world: usize },
    InvalidRoot { root: usize, world: usize },
    InvalidTimeout,
    InvalidLength { len: usize, detail: &'static str },
    /// A rank sent a header that differs from the coordinator's.
    Mismatch { seq: u64, rank: usize, detail: String },
    NonFinite { seq: u64, rank: usize },
    /// The coordinator was still waiting for these ranks at the deadline.
    Timeout { seq: u64, waiting_for: Vec<usize> },
    /// Another rank failed this operation.
    Remote { seq: u64, origin: usize, reason: String },
    Disconnected { seq: u64 },
    Protocol { seq: u64, detail: String },
    /// Failure injected by the transport (tests only).
    Injected { seq: u64, rank: usize },
    /// An earlier operation failed; rebuild the communicator.
    Poisoned,
}

impl CollectiveError {
    /// Rank blamed for the failure when it is propagated to the others.
    fn origin(&self, own_rank: usize) -> usize {
        match self {
            Self::Mismatch { rank, .. }
            | Self::NonFinite { rank, .. }
            | Self::Injected { rank, .. } => *rank,
            Self::Remote { origin, .. } => *origin,
            _ => own_rank,
        }
    }
}

impl fmt::Display for CollectiveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidWorld { world } => {
                write!(f, "world size {world} outside 1..={MAX_WORLD}")
            }
            Self::InvalidRank { rank, world } => write!(f, "rank {rank} outside world {world}"),
            Self::InvalidRoot { root, world } => write!(f, "root {root} outside world {world}"),
            Self::InvalidTimeout => write!(f, "collective timeout must be positive"),
            Self::InvalidLength { len, detail } => write!(f, "invalid length {len}: {detail}"),
            Self::Mismatch { seq, rank, detail } => {
                write!(f, "seq {seq}: rank {rank} mismatch: {detail}")
            }
            Self::NonFinite { seq, rank } => {
                write!(f, "seq {seq}: rank {rank} contributed a non-finite value")
            }
            Self::Timeout { seq, waiting_for } => {
                write!(f, "seq {seq}: timeout waiting for ranks {waiting_for:?}")
            }
            Self::Remote { seq, origin, reason } => {
                write!(f, "seq {seq}: failed on rank {origin}: {reason}")
            }
            Self::Disconnected { seq } => write!(f, "seq {seq}: peer disconnected"),
            Self::Protocol { seq, detail } => write!(f, "seq {seq}: protocol error: {detail}"),
            Self::Injected { seq, rank } => write!(f, "seq {seq}: injected failure on rank {rank}"),
            Self::Poisoned => write!(f, "communicator poisoned by an earlier failure"),
        }
    }
}

impl std::error::Error for CollectiveError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransportError {
    Timeout,
    Disconnected,
    InvalidPeer,
}

/// Point-to-point message transport. `MockTransport` is the only
/// implementation in this slice.
pub trait Transport {
    fn rank(&self) -> usize;
    fn world(&self) -> usize;
    fn send(&mut self, to: usize, envelope: Envelope) -> Result<(), TransportError>;
    /// Next message for this rank, waiting at most until `deadline`.
    fn recv_until(&mut self, deadline: Instant) -> Result<Envelope, TransportError>;
    /// Fault injection hook: this rank fails the operation `seq` locally.
    fn injected_failure(&self, _seq: u64) -> bool {
        false
    }
}

/// Per-rank communication counters. Communication time is reported apart
/// from compute so it is never hidden inside an aggregate tok/s.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CommStats {
    pub ops: u64,
    pub failed_ops: u64,
    pub messages_sent: u64,
    pub messages_received: u64,
    pub bytes_sent: u64,
    pub bytes_received: u64,
    /// Time spent blocked waiting for messages.
    pub wait_nanos: u64,
    /// Wall time inside collective calls.
    pub op_nanos: u64,
    pub last_op_nanos: u64,
    pub stale_dropped: u64,
}

impl CommStats {
    /// Bytes moved (sent + received) per second of collective wall time.
    pub fn bytes_per_second(&self) -> Option<f64> {
        if self.op_nanos == 0 {
            return None;
        }
        Some((self.bytes_sent + self.bytes_received) as f64 / (self.op_nanos as f64 * 1e-9))
    }

    pub fn line(&self, rank: usize) -> String {
        format!(
            "collectives | rank={rank} ops={} failed={} msgs_sent={} msgs_recv={} bytes_sent={} bytes_recv={} wait_ms={:.3} op_ms={:.3}",
            self.ops,
            self.failed_ops,
            self.messages_sent,
            self.messages_received,
            self.bytes_sent,
            self.bytes_received,
            self.wait_nanos as f64 / 1e6,
            self.op_nanos as f64 / 1e6,
        )
    }
}

fn nanos(d: Duration) -> u64 {
    d.as_nanos().min(u64::MAX as u128) as u64
}

pub struct Communicator<T: Transport> {
    transport: T,
    timeout: Duration,
    next_seq: u64,
    pending: VecDeque<Envelope>,
    poisoned: bool,
    stats: CommStats,
}

impl<T: Transport> Communicator<T> {
    pub fn new(transport: T, timeout: Duration) -> Result<Self, CollectiveError> {
        let world = transport.world();
        if world == 0 || world > MAX_WORLD {
            return Err(CollectiveError::InvalidWorld { world });
        }
        if transport.rank() >= world {
            return Err(CollectiveError::InvalidRank {
                rank: transport.rank(),
                world,
            });
        }
        if timeout.is_zero() {
            return Err(CollectiveError::InvalidTimeout);
        }
        Ok(Self {
            transport,
            timeout,
            next_seq: 0,
            pending: VecDeque::new(),
            poisoned: false,
            stats: CommStats::default(),
        })
    }

    pub fn rank(&self) -> usize {
        self.transport.rank()
    }

    pub fn world(&self) -> usize {
        self.transport.world()
    }

    /// Sequence number the next operation will use.
    pub fn next_seq(&self) -> u64 {
        self.next_seq
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    pub fn stats(&self) -> CommStats {
        self.stats
    }

    /// Copies `root`'s buffer into every rank's `buf`.
    pub fn broadcast(&mut self, buf: &mut [f32], root: usize) -> Result<(), CollectiveError> {
        let check = self.check_root(root);
        let data = if self.rank() == root { buf.to_vec() } else { Vec::new() };
        let header = Header { op: OpKind::Broadcast, root, reduce: None, len: buf.len() };
        let out = self.run(header, data, check)?;
        buf.copy_from_slice(&out);
        Ok(())
    }

    /// Reduces every rank's `buf` into `root`'s `buf`. Other ranks keep theirs.
    pub fn reduce(&mut self, buf: &mut [f32], op: ReduceOp, root: usize) -> Result<(), CollectiveError> {
        let check = self.check_root(root);
        let header = Header { op: OpKind::Reduce, root, reduce: Some(op), len: buf.len() };
        let out = self.run(header, buf.to_vec(), check)?;
        if self.rank() == root {
            buf.copy_from_slice(&out);
        }
        Ok(())
    }

    /// Reduces every rank's `buf` and writes the result into every `buf`.
    pub fn all_reduce(&mut self, buf: &mut [f32], op: ReduceOp) -> Result<(), CollectiveError> {
        let header = Header { op: OpKind::AllReduce, root: COORDINATOR, reduce: Some(op), len: buf.len() };
        let out = self.run(header, buf.to_vec(), Ok(()))?;
        buf.copy_from_slice(&out);
        Ok(())
    }

    /// Concatenates every rank's `input` in rank order.
    pub fn all_gather(&mut self, input: &[f32]) -> Result<Vec<f32>, CollectiveError> {
        let header = Header { op: OpKind::AllGather, root: COORDINATOR, reduce: None, len: input.len() };
        self.run(header, input.to_vec(), Ok(()))
    }

    /// Reduces every rank's `input` and returns chunk `rank` of
    /// `len / world` elements. `len` must be a multiple of the world size.
    pub fn reduce_scatter(&mut self, input: &[f32], op: ReduceOp) -> Result<Vec<f32>, CollectiveError> {
        let check = if input.len().is_multiple_of(self.world()) {
            Ok(())
        } else {
            Err(CollectiveError::InvalidLength {
                len: input.len(),
                detail: "reduce_scatter length must be a multiple of the world size",
            })
        };
        let header = Header { op: OpKind::ReduceScatter, root: COORDINATOR, reduce: Some(op), len: input.len() };
        self.run(header, input.to_vec(), check)
    }

    /// Returns once every rank has entered the same barrier.
    pub fn barrier(&mut self) -> Result<(), CollectiveError> {
        let header = Header { op: OpKind::Barrier, root: COORDINATOR, reduce: None, len: 0 };
        self.run(header, Vec::new(), Ok(())).map(|_| ())
    }

    fn check_root(&self, root: usize) -> Result<(), CollectiveError> {
        if root < self.world() {
            Ok(())
        } else {
            Err(CollectiveError::InvalidRoot { root, world: self.world() })
        }
    }

    fn run(
        &mut self,
        header: Header,
        data: Vec<f32>,
        local: Result<(), CollectiveError>,
    ) -> Result<Vec<f32>, CollectiveError> {
        if self.poisoned {
            return Err(CollectiveError::Poisoned);
        }
        let seq = self.next_seq;
        self.next_seq += 1;
        let start = Instant::now();
        let rank = self.rank();
        let deadline = if rank == COORDINATOR {
            start + self.timeout
        } else {
            start + self.timeout * 2
        };
        let local = local.and_then(|()| {
            if self.transport.injected_failure(seq) {
                Err(CollectiveError::Injected { seq, rank })
            } else {
                Ok(())
            }
        });
        let result = if rank == COORDINATOR {
            self.coordinate(seq, header, data, local, deadline)
        } else {
            self.participate(seq, header, data, local, deadline)
        };
        let elapsed = nanos(start.elapsed());
        self.stats.ops += 1;
        self.stats.op_nanos = self.stats.op_nanos.saturating_add(elapsed);
        self.stats.last_op_nanos = elapsed;
        if result.is_err() {
            self.stats.failed_ops += 1;
            self.poisoned = true;
        }
        result
    }

    fn send(&mut self, to: usize, envelope: Envelope) -> Result<(), TransportError> {
        let bytes = envelope.bytes();
        self.transport.send(to, envelope)?;
        self.stats.messages_sent += 1;
        self.stats.bytes_sent += bytes;
        Ok(())
    }

    /// Next message for `seq`. Later sequence numbers are kept for later;
    /// earlier ones are stale and dropped.
    fn recv_seq(&mut self, seq: u64, deadline: Instant) -> Result<Envelope, TransportError> {
        if let Some(pos) = self.pending.iter().position(|e| e.seq == seq) {
            return Ok(self.pending.remove(pos).expect("position is in range"));
        }
        loop {
            let waiting = Instant::now();
            let received = self.transport.recv_until(deadline);
            self.stats.wait_nanos = self.stats.wait_nanos.saturating_add(nanos(waiting.elapsed()));
            let envelope = received?;
            self.stats.messages_received += 1;
            self.stats.bytes_received += envelope.bytes();
            if envelope.seq == seq {
                return Ok(envelope);
            }
            if envelope.seq > seq && self.pending.len() < 4 * self.world() {
                self.pending.push_back(envelope);
            } else {
                self.stats.stale_dropped += 1;
            }
        }
    }

    fn participate(
        &mut self,
        seq: u64,
        header: Header,
        data: Vec<f32>,
        local: Result<(), CollectiveError>,
        deadline: Instant,
    ) -> Result<Vec<f32>, CollectiveError> {
        let from = self.rank();
        if let Err(e) = local {
            let abort = Envelope { from, seq, payload: Payload::Abort { reason: e.to_string() } };
            let _ = self.send(COORDINATOR, abort);
            return Err(e);
        }
        let contribution = Envelope { from, seq, payload: Payload::Contribute { header, data } };
        // If the coordinator already failed this operation and left, its
        // verdict may be waiting in the inbox: prefer it to `Disconnected`.
        let sent = self.send(COORDINATOR, contribution).is_ok();
        let deadline = if sent { deadline } else { Instant::now() };
        let reply = match self.recv_seq(seq, deadline) {
            Ok(reply) => reply,
            Err(_) if !sent => return Err(CollectiveError::Disconnected { seq }),
            Err(TransportError::Timeout) => {
                return Err(CollectiveError::Timeout { seq, waiting_for: vec![COORDINATOR] })
            }
            Err(_) => return Err(CollectiveError::Disconnected { seq }),
        };
        if reply.from != COORDINATOR {
            return Err(CollectiveError::Protocol {
                seq,
                detail: format!("reply from rank {} instead of the coordinator", reply.from),
            });
        }
        match reply.payload {
            Payload::Result { data } => {
                if data.len() != expected_output_len(&header, from, self.world()) {
                    return Err(CollectiveError::Protocol {
                        seq,
                        detail: format!("result has {} elements", data.len()),
                    });
                }
                Ok(data)
            }
            Payload::Error { origin, reason } => Err(CollectiveError::Remote { seq, origin, reason }),
            _ => Err(CollectiveError::Protocol { seq, detail: "unexpected message to a participant".into() }),
        }
    }

    fn coordinate(
        &mut self,
        seq: u64,
        header: Header,
        data: Vec<f32>,
        local: Result<(), CollectiveError>,
        deadline: Instant,
    ) -> Result<Vec<f32>, CollectiveError> {
        let world = self.world();
        if let Err(e) = local {
            return Err(self.fail_all(seq, e));
        }
        let mut contributions: Vec<Option<Vec<f32>>> = vec![None; world];
        contributions[COORDINATOR] = Some(data);
        let mut missing = world - 1;
        while missing > 0 {
            let envelope = match self.recv_seq(seq, deadline) {
                Ok(envelope) => envelope,
                Err(TransportError::Timeout) => {
                    let waiting_for = (0..world).filter(|&r| contributions[r].is_none()).collect();
                    return Err(self.fail_all(seq, CollectiveError::Timeout { seq, waiting_for }));
                }
                Err(_) => return Err(self.fail_all(seq, CollectiveError::Disconnected { seq })),
            };
            let from = envelope.from;
            if from == COORDINATOR || from >= world || contributions[from].is_some() {
                let e = CollectiveError::Protocol {
                    seq,
                    detail: format!("unexpected or duplicate message from rank {from}"),
                };
                return Err(self.fail_all(seq, e));
            }
            match envelope.payload {
                Payload::Contribute { header: theirs, data } => {
                    if theirs != header {
                        let detail = format!("expected {header}, got {theirs}");
                        return Err(self.fail_all(seq, CollectiveError::Mismatch { seq, rank: from, detail }));
                    }
                    if data.len() != expected_input_len(&header, from) {
                        let detail = format!("{} carries {} elements", header, data.len());
                        return Err(self.fail_all(seq, CollectiveError::Mismatch { seq, rank: from, detail }));
                    }
                    contributions[from] = Some(data);
                    missing -= 1;
                }
                Payload::Abort { reason } => {
                    return Err(self.fail_all(seq, CollectiveError::Remote { seq, origin: from, reason }));
                }
                _ => {
                    let e = CollectiveError::Protocol { seq, detail: format!("unexpected message from rank {from}") };
                    return Err(self.fail_all(seq, e));
                }
            }
        }
        let contributions: Vec<Vec<f32>> = contributions.into_iter().map(|c| c.unwrap_or_default()).collect();
        let outputs = match compute_outputs(seq, &header, &contributions) {
            Ok(outputs) => outputs,
            Err(e) => return Err(self.fail_all(seq, e)),
        };
        let mut own = Vec::new();
        let mut lost = false;
        for (rank, data) in outputs.into_iter().enumerate() {
            if rank == COORDINATOR {
                own = data;
            } else {
                let result = Envelope { from: COORDINATOR, seq, payload: Payload::Result { data } };
                lost |= self.send(rank, result).is_err();
            }
        }
        if lost {
            return Err(CollectiveError::Disconnected { seq });
        }
        Ok(own)
    }

    /// Tells every other rank that `seq` failed and returns the error.
    fn fail_all(&mut self, seq: u64, error: CollectiveError) -> CollectiveError {
        let origin = error.origin(self.rank());
        let reason = error.to_string();
        for rank in 0..self.world() {
            if rank != self.rank() {
                let message = Envelope {
                    from: self.rank(),
                    seq,
                    payload: Payload::Error { origin, reason: reason.clone() },
                };
                let _ = self.send(rank, message);
            }
        }
        error
    }
}

fn expected_input_len(header: &Header, rank: usize) -> usize {
    match header.op {
        OpKind::Broadcast if rank != header.root => 0,
        OpKind::Barrier => 0,
        _ => header.len,
    }
}

fn expected_output_len(header: &Header, rank: usize, world: usize) -> usize {
    match header.op {
        OpKind::Broadcast | OpKind::AllReduce => header.len,
        OpKind::Reduce if rank == header.root => header.len,
        OpKind::Reduce | OpKind::Barrier => 0,
        OpKind::AllGather => header.len * world,
        OpKind::ReduceScatter => header.len / world,
    }
}

/// Rank-order reduction. Sum starts from `0.0` and adds rank 0, 1, ...; Max
/// and Min start from rank 0. Fails closed on any non-finite value.
pub fn reduce_in_rank_order(
    seq: u64,
    op: ReduceOp,
    contributions: &[Vec<f32>],
) -> Result<Vec<f32>, CollectiveError> {
    for (rank, data) in contributions.iter().enumerate() {
        if data.iter().any(|x| !x.is_finite()) {
            return Err(CollectiveError::NonFinite { seq, rank });
        }
    }
    let len = contributions.first().map(Vec::len).unwrap_or(0);
    let mut acc = match op {
        ReduceOp::Sum => vec![0.0f32; len],
        ReduceOp::Max | ReduceOp::Min => contributions[0].clone(),
    };
    let skip = if op == ReduceOp::Sum { 0 } else { 1 };
    for data in contributions.iter().skip(skip) {
        for (a, &x) in acc.iter_mut().zip(data) {
            *a = match op {
                ReduceOp::Sum => *a + x,
                ReduceOp::Max => a.max(x),
                ReduceOp::Min => a.min(x),
            };
        }
    }
    Ok(acc)
}

fn compute_outputs(
    seq: u64,
    header: &Header,
    contributions: &[Vec<f32>],
) -> Result<Vec<Vec<f32>>, CollectiveError> {
    let world = contributions.len();
    let reduced = match header.reduce {
        Some(op) => Some(reduce_in_rank_order(seq, op, contributions)?),
        None => None,
    };
    let outputs = (0..world)
        .map(|rank| match header.op {
            OpKind::Broadcast => contributions[header.root].clone(),
            OpKind::AllReduce => reduced.clone().unwrap_or_default(),
            OpKind::Reduce if rank == header.root => reduced.clone().unwrap_or_default(),
            OpKind::Reduce | OpKind::Barrier => Vec::new(),
            OpKind::AllGather => contributions.concat(),
            OpKind::ReduceScatter => {
                let chunk = header.len / world;
                reduced.as_ref().map(|r| r[rank * chunk..(rank + 1) * chunk].to_vec()).unwrap_or_default()
            }
        })
        .collect();
    Ok(outputs)
}

/// Fault injected by `MockTransport` at a given rank and sequence number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// The rank's outgoing messages for `seq` are lost.
    Drop { rank: usize, seq: u64 },
    /// The rank sleeps before sending each message for `seq`.
    Delay { rank: usize, seq: u64, millis: u64 },
    /// The rank fails `seq` locally and aborts it.
    Fail { rank: usize, seq: u64 },
}

/// In-process transport: one channel per rank.
pub struct MockTransport {
    rank: usize,
    world: usize,
    inbox: Receiver<Envelope>,
    peers: Vec<Option<Sender<Envelope>>>,
    faults: Vec<Fault>,
}

impl Transport for MockTransport {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world(&self) -> usize {
        self.world
    }

    fn send(&mut self, to: usize, envelope: Envelope) -> Result<(), TransportError> {
        let peer = match self.peers.get(to) {
            Some(Some(peer)) => peer,
            _ => return Err(TransportError::InvalidPeer),
        };
        for fault in &self.faults {
            match *fault {
                Fault::Delay { rank, seq, millis } if rank == self.rank && seq == envelope.seq => {
                    thread::sleep(Duration::from_millis(millis));
                }
                Fault::Drop { rank, seq } if rank == self.rank && seq == envelope.seq => return Ok(()),
                _ => {}
            }
        }
        peer.send(envelope).map_err(|_| TransportError::Disconnected)
    }

    fn recv_until(&mut self, deadline: Instant) -> Result<Envelope, TransportError> {
        let wait = deadline.saturating_duration_since(Instant::now());
        self.inbox.recv_timeout(wait).map_err(|e| match e {
            RecvTimeoutError::Timeout => TransportError::Timeout,
            RecvTimeoutError::Disconnected => TransportError::Disconnected,
        })
    }

    fn injected_failure(&self, seq: u64) -> bool {
        self.faults
            .iter()
            .any(|f| matches!(*f, Fault::Fail { rank, seq: s } if rank == self.rank && s == seq))
    }
}

/// Fully connected mock transports for `world` ranks.
pub fn mock_transports(world: usize, faults: &[Fault]) -> Result<Vec<MockTransport>, CollectiveError> {
    if world == 0 || world > MAX_WORLD {
        return Err(CollectiveError::InvalidWorld { world });
    }
    let (senders, receivers): (Vec<_>, Vec<_>) = (0..world).map(|_| mpsc::channel()).unzip();
    Ok(receivers
        .into_iter()
        .enumerate()
        .map(|(rank, inbox)| MockTransport {
            rank,
            world,
            inbox,
            peers: senders
                .iter()
                .enumerate()
                .map(|(to, s)| if to == rank { None } else { Some(s.clone()) })
                .collect(),
            faults: faults.to_vec(),
        })
        .collect())
}

/// One communicator per rank over mock transports.
pub fn mock_world(
    world: usize,
    timeout: Duration,
    faults: &[Fault],
) -> Result<Vec<Communicator<MockTransport>>, CollectiveError> {
    mock_transports(world, faults)?
        .into_iter()
        .map(|t| Communicator::new(t, timeout))
        .collect()
}

/// Runs `f` on every rank of a mock world, one thread per rank, and returns
/// the results in rank order. A panic on any rank is re-raised here.
pub fn run_mock<R, F>(
    world: usize,
    timeout: Duration,
    faults: &[Fault],
    f: F,
) -> Result<Vec<R>, CollectiveError>
where
    R: Send,
    F: Fn(&mut Communicator<MockTransport>) -> R + Sync,
{
    let comms = mock_world(world, timeout, faults)?;
    let f = &f;
    Ok(thread::scope(|scope| {
        let handles: Vec<_> = comms
            .into_iter()
            .map(|mut comm| scope.spawn(move || f(&mut comm)))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
            .collect()
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    const T: Duration = Duration::from_secs(5);
    const SHORT: Duration = Duration::from_millis(300);

    fn values(rank: usize, len: usize) -> Vec<f32> {
        // Magnitudes chosen so that the association order changes the bits.
        (0..len)
            .map(|i| match (rank + i) % 4 {
                0 => 1.0e8,
                1 => 1.0 + rank as f32 * 0.1,
                2 => -1.0e8,
                _ => 3.0e-3 * (i as f32 + 1.0),
            })
            .collect()
    }

    fn serial_sum(world: usize, len: usize) -> Vec<f32> {
        let mut acc = vec![0.0f32; len];
        for rank in 0..world {
            for (a, x) in acc.iter_mut().zip(values(rank, len)) {
                *a += x;
            }
        }
        acc
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn world_rank_and_timeout_are_validated() {
        assert_eq!(mock_world(0, T, &[]).err(), Some(CollectiveError::InvalidWorld { world: 0 }));
        assert!(mock_world(MAX_WORLD + 1, T, &[]).is_err());
        let t = mock_transports(2, &[]).unwrap().pop().unwrap();
        assert_eq!(Communicator::new(t, Duration::ZERO).err(), Some(CollectiveError::InvalidTimeout));
        let mut t = mock_transports(2, &[]).unwrap().remove(0);
        let e = Envelope { from: 0, seq: 0, payload: Payload::Abort { reason: String::new() } };
        assert_eq!(t.send(0, e.clone()), Err(TransportError::InvalidPeer));
        assert_eq!(t.send(7, e), Err(TransportError::InvalidPeer));
    }

    #[test]
    fn all_reduce_sum_is_rank_order_and_bitwise_on_every_rank() {
        for world in 1..=5 {
            let out = run_mock(world, T, &[], |c| {
                let mut buf = values(c.rank(), 9);
                c.all_reduce(&mut buf, ReduceOp::Sum).unwrap();
                bits(&buf)
            })
            .unwrap();
            let want = bits(&serial_sum(world, 9));
            for (rank, got) in out.iter().enumerate() {
                assert_eq!(got, &want, "world={world} rank={rank}");
            }
        }
    }

    #[test]
    fn arrival_order_does_not_change_the_result() {
        let world = 4;
        let reference = run_mock(world, T, &[], |c| {
            let mut buf = values(c.rank(), 16);
            c.all_reduce(&mut buf, ReduceOp::Sum).unwrap();
            bits(&buf)
        })
        .unwrap();
        // Different ranks arrive last in each schedule.
        for late in 1..world {
            let faults: Vec<Fault> = (1..world)
                .map(|rank| Fault::Delay { rank, seq: 0, millis: if rank == late { 30 } else { (rank * 3) as u64 } })
                .collect();
            let got = run_mock(world, T, &faults, |c| {
                let mut buf = values(c.rank(), 16);
                c.all_reduce(&mut buf, ReduceOp::Sum).unwrap();
                bits(&buf)
            })
            .unwrap();
            assert_eq!(got, reference, "late rank {late}");
        }
    }

    #[test]
    fn every_operation_has_its_documented_semantics() {
        let world = 3;
        let out = run_mock(world, T, &[], |c| {
            let r = c.rank() as f32;
            let mut b = vec![r; 2];
            c.broadcast(&mut b, 2).unwrap();
            let mut red = vec![r + 1.0, -r];
            c.reduce(&mut red, ReduceOp::Sum, 1).unwrap();
            let mut max = vec![r, -r];
            c.all_reduce(&mut max, ReduceOp::Max).unwrap();
            let mut min = vec![r, -r];
            c.all_reduce(&mut min, ReduceOp::Min).unwrap();
            let gathered = c.all_gather(&[r, r * 10.0]).unwrap();
            let scattered = c.reduce_scatter(&[r, 1.0, 2.0, r, 0.5, r], ReduceOp::Sum).unwrap();
            c.barrier().unwrap();
            (b, red, max, min, gathered, scattered, c.next_seq())
        })
        .unwrap();
        for (rank, (b, red, max, min, gathered, scattered, seq)) in out.into_iter().enumerate() {
            let r = rank as f32;
            assert_eq!(b, vec![2.0, 2.0]);
            if rank == 1 {
                assert_eq!(red, vec![6.0, -3.0]);
            } else {
                assert_eq!(red, vec![r + 1.0, -r], "non-root keeps its buffer");
            }
            assert_eq!(max, vec![2.0, 0.0]);
            assert_eq!(min, vec![0.0, -2.0]);
            assert_eq!(gathered, vec![0.0, 0.0, 1.0, 10.0, 2.0, 20.0]);
            let full = [3.0, 3.0, 6.0, 3.0, 1.5, 3.0];
            assert_eq!(scattered, full[rank * 2..rank * 2 + 2].to_vec());
            assert_eq!(seq, 7, "every rank advanced the sequence once per call");
        }
    }

    #[test]
    fn long_mixed_sequences_stay_ordered_under_jitter() {
        let world = 4;
        let faults: Vec<Fault> = (0..40u64)
            .map(|seq| Fault::Delay { rank: 1 + (seq as usize * 7) % 3, seq, millis: seq % 3 })
            .collect();
        let out = run_mock(world, T, &faults, |c| {
            let mut log = Vec::new();
            for step in 0..20u64 {
                let mut buf = vec![c.rank() as f32 + step as f32; 3];
                c.all_reduce(&mut buf, ReduceOp::Sum).unwrap();
                log.push(buf[0]);
                let g = c.all_gather(&[step as f32 * 100.0 + c.rank() as f32]).unwrap();
                log.extend(g);
            }
            log
        })
        .unwrap();
        for log in &out {
            assert_eq!(log, &out[0]);
        }
        let step5 = &out[0][5 * 5..5 * 5 + 5];
        assert_eq!(step5, &[26.0, 500.0, 501.0, 502.0, 503.0]);
    }

    #[test]
    fn stats_count_messages_and_bytes() {
        let world = 3;
        let len = 10;
        let out = run_mock(world, T, &[], |c| {
            let mut buf = vec![1.0; len];
            c.all_reduce(&mut buf, ReduceOp::Sum).unwrap();
            c.stats()
        })
        .unwrap();
        let message = HEADER_BYTES + 4 * len as u64;
        let coord = out[0];
        assert_eq!((coord.ops, coord.failed_ops), (1, 0));
        assert_eq!((coord.messages_sent, coord.messages_received), (2, 2));
        assert_eq!((coord.bytes_sent, coord.bytes_received), (2 * message, 2 * message));
        for s in &out[1..] {
            assert_eq!((s.messages_sent, s.messages_received), (1, 1));
            assert_eq!((s.bytes_sent, s.bytes_received), (message, message));
            assert!(s.op_nanos >= s.wait_nanos);
            assert!(s.bytes_per_second().unwrap() > 0.0);
        }
        assert!(coord.line(0).starts_with("collectives | rank=0 ops=1"));
    }

    fn assert_every_rank_fails(results: &[Result<(), CollectiveError>], origin: usize) {
        for (rank, r) in results.iter().enumerate() {
            match r {
                Err(CollectiveError::Remote { origin: o, .. }) => assert_eq!(*o, origin, "rank {rank}"),
                Err(_) => {}
                Ok(()) => panic!("rank {rank} succeeded"),
            }
        }
    }

    #[test]
    fn length_op_and_root_mismatches_fail_on_every_rank() {
        let len = run_mock(3, T, &[], |c| {
            let mut buf = vec![1.0; if c.rank() == 1 { 5 } else { 4 }];
            c.all_reduce(&mut buf, ReduceOp::Sum)
        })
        .unwrap();
        assert!(matches!(len[0], Err(CollectiveError::Mismatch { rank: 1, .. })), "{:?}", len[0]);
        assert_every_rank_fails(&len, 1);

        let op = run_mock(3, T, &[], |c| {
            let mut buf = vec![1.0; 4];
            if c.rank() == 2 {
                c.broadcast(&mut buf, 0)
            } else {
                c.all_reduce(&mut buf, ReduceOp::Sum)
            }
        })
        .unwrap();
        assert!(matches!(op[0], Err(CollectiveError::Mismatch { rank: 2, .. })));
        assert_every_rank_fails(&op, 2);

        let root = run_mock(3, T, &[], |c| {
            let mut buf = vec![1.0; 4];
            c.reduce(&mut buf, ReduceOp::Sum, if c.rank() == 1 { 2 } else { 1 })
        })
        .unwrap();
        assert!(matches!(root[0], Err(CollectiveError::Mismatch { rank: 1, .. })));
    }

    #[test]
    fn invalid_arguments_fail_closed_without_hanging() {
        let start = Instant::now();
        let out = run_mock(3, T, &[], |c| {
            let mut buf = vec![1.0; 4];
            let root = c.broadcast(&mut buf, 3);
            let after = c.barrier();
            (root, after)
        })
        .unwrap();
        for (root, after) in out {
            assert!(matches!(root, Err(CollectiveError::InvalidRoot { root: 3, world: 3 })));
            assert_eq!(after, Err(CollectiveError::Poisoned));
        }
        let scatter = run_mock(3, T, &[], |c| c.reduce_scatter(&[1.0; 4], ReduceOp::Sum)).unwrap();
        assert!(scatter.iter().all(|r| matches!(r, Err(CollectiveError::InvalidLength { len: 4, .. }))));
        assert!(start.elapsed() < T, "argument errors must not wait for the timeout");
    }

    #[test]
    fn non_finite_contribution_is_rejected_everywhere() {
        let out = run_mock(3, T, &[], |c| {
            let mut buf = vec![1.0, if c.rank() == 2 { f32::NAN } else { 2.0 }];
            c.all_reduce(&mut buf, ReduceOp::Sum)
        })
        .unwrap();
        assert!(matches!(out[0], Err(CollectiveError::NonFinite { rank: 2, .. })));
        assert_every_rank_fails(&out, 2);
    }

    #[test]
    fn injected_failure_reaches_every_rank_and_poisons() {
        let faults = [Fault::Fail { rank: 1, seq: 1 }];
        let out = run_mock(3, T, &faults, |c| {
            let mut buf = vec![c.rank() as f32];
            let first = c.all_reduce(&mut buf, ReduceOp::Sum);
            let second = c.all_reduce(&mut buf, ReduceOp::Sum);
            let third = c.barrier();
            (first, second, third, c.is_poisoned(), c.stats().failed_ops)
        })
        .unwrap();
        for (rank, (first, second, third, poisoned, failed)) in out.into_iter().enumerate() {
            assert_eq!(first, Ok(()), "seq 0 is unaffected");
            if rank == 1 {
                assert_eq!(second, Err(CollectiveError::Injected { seq: 1, rank: 1 }));
            } else {
                assert!(matches!(second, Err(CollectiveError::Remote { seq: 1, origin: 1, .. })), "{second:?}");
            }
            assert_eq!(third, Err(CollectiveError::Poisoned));
            assert!(poisoned);
            assert_eq!(failed, 1);
        }
    }

    #[test]
    fn lost_message_times_out_and_names_the_missing_rank() {
        let start = Instant::now();
        let out = run_mock(3, SHORT, &[Fault::Drop { rank: 2, seq: 0 }], |c| {
            let mut buf = vec![1.0; 3];
            c.all_reduce(&mut buf, ReduceOp::Sum)
        })
        .unwrap();
        assert_eq!(out[0], Err(CollectiveError::Timeout { seq: 0, waiting_for: vec![2] }));
        assert_every_rank_fails(&out, 0);
        assert!(start.elapsed() < SHORT * 5, "bounded by the timeout: {:?}", start.elapsed());
    }

    #[test]
    fn a_rank_that_never_joins_cannot_deadlock_the_others() {
        let start = Instant::now();
        let out = run_mock(3, SHORT, &[], |c| {
            if c.rank() == 1 {
                return Ok(());
            }
            c.barrier()
        })
        .unwrap();
        assert_eq!(out[0], Err(CollectiveError::Timeout { seq: 0, waiting_for: vec![1] }));
        assert!(matches!(out[2], Err(CollectiveError::Remote { origin: 0, .. })));
        assert!(start.elapsed() < SHORT * 5);
    }

    #[test]
    fn coordinator_that_never_replies_times_out_participants() {
        let out = run_mock(2, SHORT, &[], |c| {
            if c.rank() == COORDINATOR {
                // Keep the endpoint alive without serving the operation.
                thread::sleep(SHORT * 3);
                return Ok(());
            }
            c.barrier()
        })
        .unwrap();
        assert_eq!(out[1], Err(CollectiveError::Timeout { seq: 0, waiting_for: vec![0] }));
    }

    #[test]
    fn world_of_one_needs_no_messages() {
        let mut comms = mock_world(1, T, &[]).unwrap();
        let c = &mut comms[0];
        let mut buf = vec![1.5, -2.0];
        c.all_reduce(&mut buf, ReduceOp::Sum).unwrap();
        assert_eq!(buf, vec![1.5, -2.0]);
        assert_eq!(c.all_gather(&[3.0]).unwrap(), vec![3.0]);
        c.barrier().unwrap();
        assert_eq!(c.stats().messages_sent + c.stats().messages_received, 0);
    }

    #[test]
    fn reduce_in_rank_order_matches_a_serial_loop() {
        let contributions: Vec<Vec<f32>> = (0..4).map(|r| values(r, 7)).collect();
        let got = reduce_in_rank_order(0, ReduceOp::Sum, &contributions).unwrap();
        assert_eq!(bits(&got), bits(&serial_sum(4, 7)));
        let inf = vec![vec![1.0], vec![f32::INFINITY]];
        assert_eq!(reduce_in_rank_order(9, ReduceOp::Max, &inf), Err(CollectiveError::NonFinite { seq: 9, rank: 1 }));
    }
}
