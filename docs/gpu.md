# GPU single-device contract (#68)

`GPU_SCHEMA_VERSION = 1`

Single-device GPU boundary on top of #67 buffers.

- `GpuRuntime::detect()` is unavailable in CI;
- hardware `kernel_matmul` fails closed;
- `staged_matmul` copies host→gpu then falls back to OptimizedCpu and records transfer cost;
- the product default stays OptimizedCpu;
- Engine `DeviceId` / `BackendId` are not extended in this slice.

Does **not** enable GPU by default and does **not** claim a measured GPU speedup.

## Backend real con wgpu (feature `gpu`)

`src/gpu_wgpu.rs`, detrás de `--features gpu` (wgpu 31: Vulkan, DX12, Metal).
Primer tramo hacia entrenar C1 en GPU:

- `GpuContext::new()` elige el adaptador de alto rendimiento. Una emulación
  por CPU (lavapipe, WARP) se rechaza salvo con `AURALIS_GPU_ALLOW_SOFTWARE=1`,
  que usan los tests.
- `matmul` en las tres formas del modelo (`A·B`, `A·Bᵀ`, `Aᵀ·B`), con tiles
  de 16×16 en memoria compartida.
- **Contrato numérico (ADR 0002): kernel tolerante y determinista.** Cada
  celda la calcula un solo hilo sumando `k = 0..inner` en orden, así que el
  resultado no depende de la GPU ni del reparto en workgroups. El driver puede
  fusionar `a*b + c`, de modo que declara el mismo límite que el tile FMA de
  CPU: `|gpu − exacto| ≤ inner · GPU_MATMUL_REL_BOUND · Σ|a·b|`
  (`GPU_MATMUL_REL_BOUND = FMA_MATMUL_REL_BOUND`). `tests/gpu_matmul.rs` lo
  comprueba en las formas de C1 y en bordes que no dividen el tile.
- `auralis-gpu info` muestra el adaptador; `auralis-gpu bench` comprueba el
  límite y mide GFLOP/s del kernel en las formas de un paso de C1.

```
cargo build --release --features gpu --bin auralis-gpu
target/release/auralis-gpu info
target/release/auralis-gpu bench
```

`train` sigue en CPU: el forward/backward del modelo y Adam en GPU son los
siguientes tramos.
