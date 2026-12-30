//! D1: transporte real por TCP para los collectives (`feature = "net"`).
//!
//! Implementa [`Transport`] con la misma estrella que el simulado: el rank 0
//! (coordinador) escucha y cada uno de los demás se conecta a él.
//!
//! Seguridad (ADR 0003, red de confianza):
//!
//! - Cada nodo tiene una clave estática X25519 ([`NodeKey`]). El coordinador
//!   tiene la lista de claves autorizadas, una por rank, y cada nodo la clave
//!   pública del coordinador. Revocar es quitar la clave de la lista.
//! - El enlace es Noise `XX_25519_ChaChaPoly_BLAKE2s` (crate `snow`, sobre
//!   primitivas de RustCrypto y dalek): autenticación mutua por las claves
//!   estáticas y cifrado autenticado de cada mensaje. Un mensaje alterado o
//!   de otra clave no se descifra y corta la conexión.
//! - En el saludo cada lado manda la versión del protocolo, el tamaño del
//!   mundo, su rank y la huella de la ejecución (código, configuración,
//!   manifest del dataset): si no coinciden, el coordinador lo rechaza con el
//!   motivo.
//! - Un rank solo puede hablar como él mismo: el coordinador descarta la
//!   conexión que mande un sobre con otro `from`.
//!
//! Los mensajes se cifran en trozos de como mucho 65 519 bytes (el límite de
//! Noise) y se reensamblan; el primero lleva la longitud total.

use crate::collectives::{Envelope, Header, OpKind, Payload, ReduceOp, Transport, TransportError, COORDINATOR, MAX_WORLD};
use std::fmt;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Version of the wire protocol (handshake, framing and envelope codec).
pub const NET_SCHEMA_VERSION: u32 = 1;
const NOISE: &str = "Noise_XX_25519_ChaChaPoly_BLAKE2s";
const NOISE_MAX: usize = 65_535;
const TAG: usize = 16;
const CHUNK: usize = NOISE_MAX - TAG;
/// Largest message accepted (a few hundred M parameters of f32 gradients).
pub const MAX_MESSAGE_BYTES: u64 = 4 << 30;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NetError {
    Io(String),
    Noise(String),
    /// The other side is not who it should be, or speaks another version.
    Rejected(String),
    Timeout,
    Config(String),
}

impl fmt::Display for NetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "red: {e}"),
            Self::Noise(e) => write!(f, "cifrado: {e}"),
            Self::Rejected(e) => write!(f, "rechazado: {e}"),
            Self::Timeout => write!(f, "tiempo de espera agotado"),
            Self::Config(e) => write!(f, "configuración: {e}"),
        }
    }
}

impl std::error::Error for NetError {}

impl From<std::io::Error> for NetError {
    fn from(e: std::io::Error) -> Self {
        if matches!(e.kind(), std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock) {
            Self::Timeout
        } else {
            Self::Io(e.to_string())
        }
    }
}

impl From<snow::Error> for NetError {
    fn from(e: snow::Error) -> Self {
        Self::Noise(e.to_string())
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex32(text: &str) -> Result<[u8; 32], NetError> {
    let text = text.trim();
    if text.len() != 64 {
        return Err(NetError::Config(format!("se esperaban 64 cifras hexadecimales, hay {}", text.len())));
    }
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).map_err(|_| NetError::Config("clave no hexadecimal".into()))?;
    }
    Ok(out)
}

/// A node's static X25519 key.
#[derive(Clone)]
pub struct NodeKey {
    secret: [u8; 32],
    public: [u8; 32],
}

impl fmt::Debug for NodeKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "NodeKey({})", self.public_hex())
    }
}

impl NodeKey {
    /// A new random key (from the operating system's generator).
    pub fn generate() -> Result<Self, NetError> {
        let kp = snow::Builder::new(NOISE.parse()?).generate_keypair()?;
        let mut secret = [0u8; 32];
        let mut public = [0u8; 32];
        secret.copy_from_slice(&kp.private);
        public.copy_from_slice(&kp.public);
        Ok(Self { secret, public })
    }

    pub fn public(&self) -> [u8; 32] {
        self.public
    }

    pub fn public_hex(&self) -> String {
        hex(&self.public)
    }

    /// Secret file: `auralis_node_key=1`, then the secret and the public key.
    pub fn to_text(&self) -> String {
        format!("auralis_node_key=1\nsecret={}\npublic={}\n", hex(&self.secret), hex(&self.public))
    }

    pub fn from_text(text: &str) -> Result<Self, NetError> {
        let mut lines = text.lines();
        if lines.next() != Some("auralis_node_key=1") {
            return Err(NetError::Config("no es una clave auralis_node_key=1".into()));
        }
        let field = |line: Option<&str>, name: &str| -> Result<[u8; 32], NetError> {
            unhex32(line.and_then(|l| l.strip_prefix(name)).ok_or_else(|| NetError::Config(format!("falta {name}")))?)
        };
        let secret = field(lines.next(), "secret=")?;
        let public = field(lines.next(), "public=")?;
        Ok(Self { secret, public })
    }
}

/// A public key as written in an authorized-keys list.
pub fn parse_public(text: &str) -> Result<[u8; 32], NetError> {
    unhex32(text)
}

/// What both ends of a link must agree on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NetConfig {
    pub world: usize,
    /// Fingerprint of the run (code, configuration, dataset manifest): a node
    /// built from something else is turned away.
    pub fingerprint: String,
    /// How long the handshakes may take.
    pub timeout: Duration,
}

fn hello(rank: usize, cfg: &NetConfig) -> Vec<u8> {
    format!("auralis_net={NET_SCHEMA_VERSION}\nworld={}\nrank={rank}\nfingerprint={}\n", cfg.world, cfg.fingerprint).into_bytes()
}

/// `(rank, world, fingerprint)` of a hello, or why it is not one.
fn parse_hello(bytes: &[u8]) -> Result<(usize, usize, String), String> {
    let text = std::str::from_utf8(bytes).map_err(|_| "saludo no UTF-8".to_string())?;
    let mut get = |key: &str| -> Result<String, String> {
        text.lines()
            .find_map(|l| l.strip_prefix(key).and_then(|v| v.strip_prefix('=')))
            .map(str::to_string)
            .ok_or(format!("saludo sin {key}"))
    };
    let version = get("auralis_net")?;
    if version != NET_SCHEMA_VERSION.to_string() {
        return Err(format!("protocolo {version}, se esperaba {NET_SCHEMA_VERSION}"));
    }
    let num = |v: String, k: &str| v.parse::<usize>().map_err(|_| format!("{k} no numérico"));
    Ok((num(get("rank")?, "rank")?, num(get("world")?, "world")?, get("fingerprint")?))
}

fn write_frame(stream: &mut TcpStream, bytes: &[u8]) -> Result<(), NetError> {
    let len = u16::try_from(bytes.len()).map_err(|_| NetError::Noise("trozo demasiado grande".into()))?;
    stream.write_all(&len.to_le_bytes())?;
    stream.write_all(bytes)?;
    Ok(())
}

fn read_frame(stream: &mut TcpStream) -> Result<Vec<u8>, NetError> {
    let mut len = [0u8; 2];
    stream.read_exact(&mut len)?;
    let mut buf = vec![0u8; u16::from_le_bytes(len) as usize];
    stream.read_exact(&mut buf)?;
    Ok(buf)
}

/// One encrypted link: the stream and the Noise transport state.
struct Link {
    stream: TcpStream,
    state: Arc<Mutex<snow::TransportState>>,
}

impl Link {
    fn send(&mut self, message: &[u8]) -> Result<(), NetError> {
        let mut plain = Vec::with_capacity(8 + message.len());
        plain.extend_from_slice(&(message.len() as u64).to_le_bytes());
        plain.extend_from_slice(message);
        let mut out = vec![0u8; NOISE_MAX];
        let mut state = self.state.lock().map_err(|_| NetError::Noise("estado envenenado".into()))?;
        for chunk in plain.chunks(CHUNK) {
            let n = state.write_message(chunk, &mut out)?;
            write_frame(&mut self.stream, &out[..n])?;
        }
        Ok(())
    }

    fn recv(stream: &mut TcpStream, state: &Mutex<snow::TransportState>) -> Result<Vec<u8>, NetError> {
        let mut buf = vec![0u8; NOISE_MAX];
        let decrypt = |frame: &[u8], buf: &mut [u8]| -> Result<usize, NetError> {
            Ok(state.lock().map_err(|_| NetError::Noise("estado envenenado".into()))?.read_message(frame, buf)?)
        };
        let first = read_frame(stream)?;
        let n = decrypt(&first, &mut buf)?;
        if n < 8 {
            return Err(NetError::Noise("mensaje sin longitud".into()));
        }
        let total = u64::from_le_bytes(buf[..8].try_into().expect("8 bytes"));
        if total > MAX_MESSAGE_BYTES {
            return Err(NetError::Noise(format!("mensaje de {total} bytes")));
        }
        let mut out = Vec::with_capacity(total as usize);
        out.extend_from_slice(&buf[8..n]);
        while (out.len() as u64) < total {
            let frame = read_frame(stream)?;
            let n = decrypt(&frame, &mut buf)?;
            out.extend_from_slice(&buf[..n]);
        }
        if out.len() as u64 != total {
            return Err(NetError::Noise("longitud del mensaje incorrecta".into()));
        }
        Ok(out)
    }
}

/// Handshake as the coordinator (Noise responder). Returns the link and the
/// peer's rank, checked against `authorized` and `cfg`.
fn accept_one(stream: TcpStream, key: &NodeKey, authorized: &[[u8; 32]], cfg: &NetConfig, taken: &[bool]) -> Result<(Link, usize), NetError> {
    let mut stream = stream;
    stream.set_read_timeout(Some(cfg.timeout))?;
    stream.set_write_timeout(Some(cfg.timeout))?;
    stream.set_nodelay(true)?;
    let mut hs = snow::Builder::new(NOISE.parse()?).local_private_key(&key.secret)?.build_responder()?;
    let mut buf = vec![0u8; NOISE_MAX];
    // -> e
    hs.read_message(&read_frame(&mut stream)?, &mut buf)?;
    // <- e, ee, s, es (+ coordinator hello)
    let n = hs.write_message(&hello(COORDINATOR, cfg), &mut buf)?;
    write_frame(&mut stream, &buf[..n])?;
    // -> s, se (+ participant hello)
    let n = hs.read_message(&read_frame(&mut stream)?, &mut buf)?;
    let remote: [u8; 32] = hs
        .get_remote_static()
        .and_then(|k| k.try_into().ok())
        .ok_or_else(|| NetError::Noise("sin clave estática".into()))?;
    let mut state = hs.into_transport_mode()?;
    let verdict = (|| {
        let (rank, world, fingerprint) = parse_hello(&buf[..n])?;
        if world != cfg.world {
            return Err(format!("mundo de {world} nodos, aquí es de {}", cfg.world));
        }
        if fingerprint != cfg.fingerprint {
            return Err(format!("huella {fingerprint}, aquí es {}", cfg.fingerprint));
        }
        if rank == COORDINATOR || rank >= cfg.world {
            return Err(format!("rank {rank} no válido"));
        }
        if authorized.get(rank) != Some(&remote) {
            return Err(format!("la clave {} no está autorizada para el rank {rank}", hex(&remote)));
        }
        if taken[rank] {
            return Err(format!("el rank {rank} ya está conectado"));
        }
        Ok(rank)
    })();
    let reply = match &verdict {
        Ok(_) => "ok".to_string(),
        Err(why) => format!("no: {why}"),
    };
    let n = state.write_message(reply.as_bytes(), &mut buf)?;
    write_frame(&mut stream, &buf[..n])?;
    let rank = verdict.map_err(NetError::Rejected)?;
    stream.set_read_timeout(None)?;
    Ok((Link { stream, state: Arc::new(Mutex::new(state)) }, rank))
}

/// Handshake as a participant (Noise initiator), checking the coordinator's key.
fn connect_one(stream: TcpStream, rank: usize, key: &NodeKey, coordinator: &[u8; 32], cfg: &NetConfig) -> Result<Link, NetError> {
    let mut stream = stream;
    stream.set_read_timeout(Some(cfg.timeout))?;
    stream.set_write_timeout(Some(cfg.timeout))?;
    stream.set_nodelay(true)?;
    let mut hs = snow::Builder::new(NOISE.parse()?).local_private_key(&key.secret)?.build_initiator()?;
    let mut buf = vec![0u8; NOISE_MAX];
    let n = hs.write_message(&[], &mut buf)?;
    write_frame(&mut stream, &buf[..n])?;
    let n = hs.read_message(&read_frame(&mut stream)?, &mut buf)?;
    if hs.get_remote_static() != Some(&coordinator[..]) {
        return Err(NetError::Rejected("el coordinador no tiene la clave esperada".into()));
    }
    let (their_rank, world, fingerprint) = parse_hello(&buf[..n]).map_err(NetError::Rejected)?;
    if their_rank != COORDINATOR || world != cfg.world || fingerprint != cfg.fingerprint {
        return Err(NetError::Rejected(format!(
            "el coordinador es de otra ejecución (mundo {world}, huella {fingerprint}); aquí mundo {}, huella {}",
            cfg.world, cfg.fingerprint
        )));
    }
    let n = hs.write_message(&hello(rank, cfg), &mut buf)?;
    write_frame(&mut stream, &buf[..n])?;
    let mut state = hs.into_transport_mode()?;
    let n = state.read_message(&read_frame(&mut stream)?, &mut buf)?;
    let reply = String::from_utf8_lossy(&buf[..n]).into_owned();
    if reply != "ok" {
        return Err(NetError::Rejected(reply.trim_start_matches("no: ").to_string()));
    }
    stream.set_read_timeout(None)?;
    Ok(Link { stream, state: Arc::new(Mutex::new(state)) })
}

/// [`Transport`] over encrypted TCP links in a star around rank 0.
pub struct TcpTransport {
    rank: usize,
    world: usize,
    /// `links[r]`: the link to rank `r` (the coordinator has one per rank,
    /// a participant only `links[0]`).
    links: Vec<Option<Link>>,
    inbox: Receiver<Envelope>,
}

impl TcpTransport {
    /// The coordinator: accepts one connection per rank `1..world` on
    /// `listener`, each with the key in `authorized[rank]` (index 0 unused),
    /// until all are in or `cfg.timeout` passes. Connections that fail the
    /// checks are turned away with the reason and do not stop the others.
    pub fn coordinator(listener: &TcpListener, key: &NodeKey, authorized: &[[u8; 32]], cfg: &NetConfig) -> Result<Self, NetError> {
        if cfg.world == 0 || cfg.world > MAX_WORLD || authorized.len() != cfg.world {
            return Err(NetError::Config(format!("{} claves para un mundo de {}", authorized.len(), cfg.world)));
        }
        let deadline = Instant::now() + cfg.timeout;
        listener.set_nonblocking(true)?;
        let mut links: Vec<Option<Link>> = (0..cfg.world).map(|_| None).collect();
        let mut taken = vec![false; cfg.world];
        taken[COORDINATOR] = true;
        while taken.iter().any(|t| !t) {
            if Instant::now() >= deadline {
                let missing: Vec<usize> = (0..cfg.world).filter(|&r| !taken[r]).collect();
                return Err(NetError::Rejected(format!("no se conectaron los ranks {missing:?}")));
            }
            match listener.accept() {
                Ok((stream, _)) => {
                    stream.set_nonblocking(false)?;
                    match accept_one(stream, key, authorized, cfg, &taken) {
                        Ok((link, rank)) => {
                            taken[rank] = true;
                            links[rank] = Some(link);
                        }
                        Err(e) => eprintln!("net | conexión rechazada: {e}"),
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(5)),
                Err(e) => return Err(e.into()),
            }
        }
        listener.set_nonblocking(false)?;
        Ok(Self::start(COORDINATOR, cfg.world, links))
    }

    /// A participant: connects to the coordinator at `addr` as `rank`,
    /// retrying until `cfg.timeout` while it is not listening yet.
    pub fn participant(addr: impl ToSocketAddrs, rank: usize, key: &NodeKey, coordinator: &[u8; 32], cfg: &NetConfig) -> Result<Self, NetError> {
        if rank == COORDINATOR || rank >= cfg.world {
            return Err(NetError::Config(format!("rank {rank} fuera de 1..{}", cfg.world)));
        }
        let addrs: Vec<SocketAddr> = addr.to_socket_addrs()?.collect();
        let deadline = Instant::now() + cfg.timeout;
        let stream = loop {
            match addrs.iter().find_map(|a| TcpStream::connect_timeout(a, Duration::from_secs(2)).ok()) {
                Some(s) => break s,
                None if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(50)),
                None => return Err(NetError::Timeout),
            }
        };
        let link = connect_one(stream, rank, key, coordinator, cfg)?;
        let mut links: Vec<Option<Link>> = (0..cfg.world).map(|_| None).collect();
        links[COORDINATOR] = Some(link);
        Ok(Self::start(rank, cfg.world, links))
    }

    /// One reader thread per link feeds the inbox. A link that fails (closed,
    /// tampered or speaking for another rank) is dropped: the collectives see
    /// its rank as missing and fail closed by timeout.
    fn start(rank: usize, world: usize, links: Vec<Option<Link>>) -> Self {
        let (tx, inbox) = mpsc::channel();
        for (peer, link) in links.iter().enumerate() {
            let Some(link) = link else { continue };
            let mut stream = link.stream.try_clone().expect("clone TCP stream");
            let state = Arc::clone(&link.state);
            let tx: Sender<Envelope> = tx.clone();
            std::thread::spawn(move || loop {
                let message = match Link::recv(&mut stream, &state) {
                    Ok(m) => m,
                    Err(_) => break,
                };
                match decode_envelope(&message) {
                    Ok(env) if env.from == peer => {
                        if tx.send(env).is_err() {
                            break;
                        }
                    }
                    _ => {
                        let _ = stream.shutdown(std::net::Shutdown::Both);
                        break;
                    }
                }
            });
        }
        Self { rank, world, links, inbox }
    }
}

impl fmt::Debug for TcpTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "TcpTransport(rank {} de {})", self.rank, self.world)
    }
}

impl Transport for TcpTransport {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world(&self) -> usize {
        self.world
    }

    fn send(&mut self, to: usize, envelope: Envelope) -> Result<(), TransportError> {
        let link = match self.links.get_mut(to) {
            Some(Some(link)) => link,
            _ => return Err(TransportError::InvalidPeer),
        };
        link.send(&encode_envelope(&envelope)).map_err(|_| TransportError::Disconnected)
    }

    fn recv_until(&mut self, deadline: Instant) -> Result<Envelope, TransportError> {
        let wait = deadline.saturating_duration_since(Instant::now());
        self.inbox.recv_timeout(wait).map_err(|e| match e {
            RecvTimeoutError::Timeout => TransportError::Timeout,
            RecvTimeoutError::Disconnected => TransportError::Disconnected,
        })
    }
}

impl Drop for TcpTransport {
    fn drop(&mut self) {
        for link in self.links.iter().flatten() {
            let _ = link.stream.shutdown(std::net::Shutdown::Both);
        }
    }
}

// ---------------- envelope codec ----------------

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_str(out: &mut Vec<u8>, s: &str) {
    put_u64(out, s.len() as u64);
    out.extend_from_slice(s.as_bytes());
}
fn put_f32s(out: &mut Vec<u8>, data: &[f32]) {
    put_u64(out, data.len() as u64);
    out.reserve(data.len() * 4);
    for x in data {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

/// Bytes of an envelope (little endian; versioned by [`NET_SCHEMA_VERSION`]).
pub fn encode_envelope(e: &Envelope) -> Vec<u8> {
    let mut out = Vec::new();
    put_u32(&mut out, e.from as u32);
    put_u64(&mut out, e.seq);
    match &e.payload {
        Payload::Contribute { header, data } => {
            out.push(0);
            out.push(match header.op {
                OpKind::Broadcast => 0,
                OpKind::Reduce => 1,
                OpKind::AllReduce => 2,
                OpKind::AllGather => 3,
                OpKind::ReduceScatter => 4,
                OpKind::Barrier => 5,
            });
            put_u32(&mut out, header.root as u32);
            out.push(match header.reduce {
                None => 0,
                Some(ReduceOp::Sum) => 1,
                Some(ReduceOp::Max) => 2,
                Some(ReduceOp::Min) => 3,
            });
            put_u64(&mut out, header.len as u64);
            put_f32s(&mut out, data);
        }
        Payload::Abort { reason } => {
            out.push(1);
            put_str(&mut out, reason);
        }
        Payload::Result { data } => {
            out.push(2);
            put_f32s(&mut out, data);
        }
        Payload::Error { origin, reason } => {
            out.push(3);
            put_u32(&mut out, *origin as u32);
            put_str(&mut out, reason);
        }
    }
    out
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], String> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.bytes.len()).ok_or("sobre truncado")?;
        let s = &self.bytes[self.at..end];
        self.at = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("4 bytes")))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().expect("8 bytes")))
    }
    fn len(&mut self, unit: usize) -> Result<usize, String> {
        let n = self.u64()?;
        let n = usize::try_from(n).map_err(|_| "longitud enorme")?;
        if n.checked_mul(unit).is_none_or(|b| b > self.bytes.len() - self.at) {
            return Err("longitud fuera del sobre".into());
        }
        Ok(n)
    }
    fn string(&mut self) -> Result<String, String> {
        let n = self.len(1)?;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|_| "texto no UTF-8".into())
    }
    fn f32s(&mut self) -> Result<Vec<f32>, String> {
        let n = self.len(4)?;
        Ok(self.take(n * 4)?.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().expect("4 bytes"))).collect())
    }
}

/// Inverse of [`encode_envelope`]; rejects anything malformed or trailing.
pub fn decode_envelope(bytes: &[u8]) -> Result<Envelope, String> {
    let mut r = Reader { bytes, at: 0 };
    let from = r.u32()? as usize;
    let seq = r.u64()?;
    let payload = match r.u8()? {
        0 => {
            let op = match r.u8()? {
                0 => OpKind::Broadcast,
                1 => OpKind::Reduce,
                2 => OpKind::AllReduce,
                3 => OpKind::AllGather,
                4 => OpKind::ReduceScatter,
                5 => OpKind::Barrier,
                _ => return Err("operación desconocida".into()),
            };
            let root = r.u32()? as usize;
            let reduce = match r.u8()? {
                0 => None,
                1 => Some(ReduceOp::Sum),
                2 => Some(ReduceOp::Max),
                3 => Some(ReduceOp::Min),
                _ => return Err("reducción desconocida".into()),
            };
            let len = usize::try_from(r.u64()?).map_err(|_| "longitud enorme")?;
            let data = r.f32s()?;
            Payload::Contribute { header: Header { op, root, reduce, len }, data }
        }
        1 => Payload::Abort { reason: r.string()? },
        2 => Payload::Result { data: r.f32s()? },
        3 => {
            let origin = r.u32()? as usize;
            Payload::Error { origin, reason: r.string()? }
        }
        _ => return Err("tipo de mensaje desconocido".into()),
    };
    if r.at != bytes.len() {
        return Err("bytes sobrantes tras el sobre".into());
    }
    Ok(Envelope { from, seq, payload })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn envelopes_round_trip_and_malformed_ones_are_refused() {
        let header = Header { op: OpKind::ReduceScatter, root: 2, reduce: Some(ReduceOp::Max), len: 3 };
        for payload in [
            Payload::Contribute { header, data: vec![1.0, -0.0, f32::MIN_POSITIVE] },
            Payload::Abort { reason: "falló aquí".into() },
            Payload::Result { data: vec![] },
            Payload::Error { origin: 3, reason: "ñ".into() },
        ] {
            let e = Envelope { from: 5, seq: 1 << 40, payload };
            let bytes = encode_envelope(&e);
            assert_eq!(decode_envelope(&bytes).unwrap(), e);
            assert!(decode_envelope(&bytes[..bytes.len() - 1]).is_err());
            let mut extra = bytes.clone();
            extra.push(0);
            assert!(decode_envelope(&extra).is_err());
        }
        // A length that points past the end is refused without allocating it.
        let mut bad = encode_envelope(&Envelope { from: 0, seq: 0, payload: Payload::Result { data: vec![1.0] } });
        let at = bad.len() - 12;
        bad[at..at + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(decode_envelope(&bad).is_err());
    }

    #[test]
    fn keys_round_trip_and_hellos_parse() {
        let k = NodeKey::generate().unwrap();
        let back = NodeKey::from_text(&k.to_text()).unwrap();
        assert_eq!((back.secret, back.public), (k.secret, k.public));
        assert_eq!(parse_public(&k.public_hex()).unwrap(), k.public());
        assert!(NodeKey::from_text("otra cosa").is_err());
        assert!(parse_public("abc").is_err());
        let cfg = NetConfig { world: 3, fingerprint: "c0ffee".into(), timeout: Duration::from_secs(1) };
        assert_eq!(parse_hello(&hello(2, &cfg)).unwrap(), (2, 3, "c0ffee".into()));
        assert!(parse_hello(b"auralis_net=99\nworld=3\nrank=1\nfingerprint=x\n").is_err());
    }
}
