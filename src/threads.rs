//! Número de threads de CPU (E3, #89; diseño en docs/e3-cpu-parallelism.md).
//!
//! `AURALIS_THREADS=N` pide N workers para el backward por ejemplo del
//! entrenamiento (`batch::backward_deterministic_batch_from_stream_parallel_into`).
//! Por defecto 1. El número de threads no cambia ningún resultado: el reparto
//! es por ejemplo y la suma se hace en orden de ejemplo en el llamador.
//!
//! No hay pool persistente: el backward usa `std::thread::scope` (un thread por
//! worker y oleada de ejemplos, nunca por operación), que permite tomar
//! prestado el modelo sin `unsafe` ni copias. Cada oleada cuesta decenas de
//! microsegundos frente a milisegundos de trabajo por ejemplo.

use std::thread;

/// Techo de threads para no saturar runners compartidos.
pub const MAX_THREADS: usize = 8;

/// Variable de entorno que pide threads (`AURALIS_THREADS=N`).
pub const THREADS_ENV: &str = "AURALIS_THREADS";

/// Interpreta un valor de `AURALIS_THREADS`. Solo enteros 1..=MAX_THREADS.
pub fn parse_threads(raw: &str) -> Result<usize, String> {
    let n: usize = raw
        .trim()
        .parse()
        .map_err(|_| format!("{THREADS_ENV} must be an integer, got {raw:?}"))?;
    if n == 0 || n > MAX_THREADS {
        return Err(format!("{THREADS_ENV} must be in 1..={MAX_THREADS}, got {n}"));
    }
    Ok(n)
}

/// Threads efectivos: lo pedido (o `AURALIS_THREADS`, o 1), recortado a los
/// núcleos disponibles y a `MAX_THREADS`. Un valor de entorno inválido vale 1.
pub fn effective_threads(requested: Option<usize>) -> usize {
    let wanted = match requested {
        Some(n) => n,
        None => std::env::var(THREADS_ENV)
            .ok()
            .and_then(|raw| parse_threads(&raw).ok())
            .unwrap_or(1),
    };
    let available = thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    wanted.clamp(1, MAX_THREADS).min(available.max(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_threads_accepts_only_the_documented_range() {
        assert_eq!(parse_threads("1").unwrap(), 1);
        assert_eq!(parse_threads(" 8 ").unwrap(), 8);
        for bad in ["0", "9", "-1", "two", ""] {
            assert!(parse_threads(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn effective_threads_is_clamped() {
        assert_eq!(effective_threads(Some(0)), 1);
        assert_eq!(effective_threads(Some(1)), 1);
        let cap = thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(MAX_THREADS);
        assert_eq!(effective_threads(Some(64)), cap);
    }
}
