//! #68 real GPU backend over wgpu (Vulkan, DX12, Metal), behind the `gpu`
//! cargo feature.
//!
//! First slice: device discovery and matrix multiplication in the three forms
//! the model uses (`A·B`, `A·Bᵀ`, `Aᵀ·B`). Every output cell is owned by one
//! GPU thread that accumulates `k = 0..inner` in order, so the result is
//! deterministic (ADR 0002, point 1): it does not depend on the GPU, the
//! number of workgroups or the scheduling. The driver may contract `a*b + c`
//! into one fused operation, so the kernel is *tolerant*: it declares the same
//! per-cell bound as the CPU FMA tile, [`crate::kernels::FMA_MATMUL_REL_BOUND`],
//! and `tests/gpu_matmul.rs` checks it against the exact CPU reference.
//!
//! No `unsafe` (ADR 0001). The CPU stays the default; nothing here is used by
//! `train` until the model path is ported.

use std::fmt;

/// Side of the square output tile one workgroup computes, in cells
/// (16×16 threads, 4×4 cells each).
pub const GPU_TILE: u32 = 64;

/// Declared per-cell tolerance of the GPU matmul against the exact CPU
/// reference: `|gpu - exact| <= inner * GPU_MATMUL_REL_BOUND * Σ_k |a·b|`.
pub const GPU_MATMUL_REL_BOUND: f32 = crate::kernels::FMA_MATMUL_REL_BOUND;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GpuError {
    /// No adapter that wgpu can drive.
    NoAdapter(String),
    /// The adapter refused a device with the limits we need.
    Device(String),
    /// Buffer sizes do not match the declared shape.
    Shape,
    /// Mapping a result back to the host failed.
    Readback(String),
}

/// Waits for the GPU to finish what was submitted, at most
/// `AURALIS_GPU_TIMEOUT_S` seconds (default 300). Without a limit a driver
/// reset (Windows TDR) can leave the process waiting forever with no error;
/// with it the caller gets [`GpuError::Readback`] and a run can stop or be
/// relaunched.
pub fn wait_gpu(device: &wgpu::Device) -> Result<(), GpuError> {
    let secs = std::env::var("AURALIS_GPU_TIMEOUT_S")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&s| s > 0)
        .unwrap_or(300);
    device
        .poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(std::time::Duration::from_secs(secs)) })
        .map(|_| ())
        .map_err(|e| match e {
            wgpu::PollError::Timeout => GpuError::Readback(format!(
                "la GPU no respondió en {secs} s (¿reinicio del controlador?); relanza el proceso"
            )),
            other => GpuError::Readback(other.to_string()),
        })
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpuError::NoAdapter(e) => write!(f, "no hay GPU disponible: {e}"),
            GpuError::Device(e) => write!(f, "la GPU rechazó el dispositivo: {e}"),
            GpuError::Shape => write!(f, "forma de matriz inválida"),
            GpuError::Readback(e) => write!(f, "fallo al leer el resultado de la GPU: {e}"),
        }
    }
}

impl std::error::Error for GpuError {}

/// What the adapter says about itself, for `auralis gpu-info` and provenance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub driver: String,
    pub max_storage_buffer_bytes: u64,
    /// Shader features that faster kernels could use, as the adapter
    /// reports them: `shader_f16`, `subgroup` and the cooperative matrix
    /// (tensor core) configurations, `MxNxK ab->cr`. Only reported.
    pub extras: String,
}

impl GpuInfo {
    /// `true` for CPU emulations such as lavapipe/llvmpipe or WARP, which are
    /// valid for correctness tests and useless for speed.
    pub fn is_software(&self) -> bool {
        self.device_type == "Cpu"
    }
}

/// Which operand is read transposed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatmulForm {
    /// `out[rows×cols] = A[rows×inner] · B[inner×cols]`
    AB,
    /// `out[rows×cols] = A[rows×inner] · B[cols×inner]ᵀ`
    ABt,
    /// `out[rows×cols] = A[inner×rows]ᵀ · B[inner×cols]`
    AtB,
}

impl MatmulForm {
    fn code(self) -> u32 {
        match self {
            MatmulForm::AB => 0,
            MatmulForm::ABt => 1,
            MatmulForm::AtB => 2,
        }
    }
}

const MATMUL_WGSL: &str = r#"
struct Dims { rows: u32, inner: u32, cols: u32, form: u32 }

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> d: Dims;

const BM: u32 = 64u;
const BK: u32 = 16u;
var<workgroup> sa: array<f32, 1024>; // [BK][BM]
var<workgroup> sb: array<f32, 1024>; // [BK][BM]

fn load_a(i: u32, k: u32) -> f32 {
    if (i >= d.rows || k >= d.inner) { return 0.0; }
    if (d.form == 2u) { return a[k * d.rows + i]; }
    return a[i * d.inner + k];
}

fn load_b(k: u32, j: u32) -> f32 {
    if (k >= d.inner || j >= d.cols) { return 0.0; }
    if (d.form == 1u) { return b[j * d.inner + k]; }
    return b[k * d.cols + j];
}

fn store(i: u32, j: u32, v: f32) {
    if (i < d.rows && j < d.cols) { out[i * d.cols + j] = v; }
}

// A 16×16 workgroup computes a 64×64 tile; each thread the 4×4 cells
// (l.y + 16r, l.x + 16c). Same k order for every cell and every launch.
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) w: vec3<u32>,
        @builtin(local_invocation_id) l: vec3<u32>) {
    let tid = l.y * 16u + l.x;
    let row0 = w.y * BM;
    let col0 = w.x * BM;
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    let tiles = (d.inner + BK - 1u) / BK;
    for (var t = 0u; t < tiles; t = t + 1u) {
        let k0 = t * BK;
        for (var r = 0u; r < 4u; r = r + 1u) {
            let e = tid + r * 256u;
            var ii = e / BK;
            var ka = e % BK;
            if (d.form == 2u) { ii = e % BM; ka = e / BM; }
            sa[ka * BM + ii] = load_a(row0 + ii, k0 + ka);
            var jj = e % BM;
            var kb = e / BM;
            if (d.form == 1u) { jj = e / BK; kb = e % BK; }
            sb[kb * BM + jj] = load_b(k0 + kb, col0 + jj);
        }
        workgroupBarrier();
        for (var kk = 0u; kk < BK; kk = kk + 1u) {
            let bo = kk * BM + l.x;
            let bv = vec4<f32>(sb[bo], sb[bo + 16u], sb[bo + 32u], sb[bo + 48u]);
            let ao = kk * BM + l.y;
            acc0 = acc0 + sa[ao] * bv;
            acc1 = acc1 + sa[ao + 16u] * bv;
            acc2 = acc2 + sa[ao + 32u] * bv;
            acc3 = acc3 + sa[ao + 48u] * bv;
        }
        workgroupBarrier();
    }
    let i = row0 + l.y;
    let j = col0 + l.x;
    for (var c = 0u; c < 4u; c = c + 1u) {
        store(i, j + 16u * c, acc0[c]);
        store(i + 16u, j + 16u * c, acc1[c]);
        store(i + 32u, j + 16u * c, acc2[c]);
        store(i + 48u, j + 16u * c, acc3[c]);
    }
}
"#;

/// One GPU device with the matmul pipeline compiled.
pub struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: GpuInfo,
    matmul: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

impl GpuContext {
    /// Picks the high-performance adapter. `AURALIS_GPU_ALLOW_SOFTWARE=1`
    /// accepts a CPU emulation (used by the tests on machines without a GPU).
    pub fn new() -> Result<Self, GpuError> {
        pollster::block_on(Self::new_async())
    }

    async fn new_async() -> Result<Self, GpuError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
                ..Default::default()
            })
            .await
            .map_err(|e| GpuError::NoAdapter(e.to_string()))?;
        let ai = adapter.get_info();
        let info = GpuInfo {
            name: ai.name.clone(),
            backend: format!("{:?}", ai.backend),
            device_type: format!("{:?}", ai.device_type),
            driver: format!("{} {}", ai.driver, ai.driver_info).trim().to_string(),
            max_storage_buffer_bytes: adapter.limits().max_storage_buffer_binding_size as u64,
            extras: {
                let f = adapter.features();
                let mut e = vec![
                    format!("shader_f16={}", f.contains(wgpu::Features::SHADER_F16)),
                    format!("subgroup={}", f.contains(wgpu::Features::SUBGROUP)),
                ];
                let coop: Vec<String> = adapter
                    .cooperative_matrix_properties()
                    .iter()
                    .map(|p| format!("{}x{}x{} {:?}->{:?}", p.m_size, p.n_size, p.k_size, p.ab_type, p.cr_type))
                    .collect();
                e.push(format!(
                    "cooperative_matrix={}",
                    if coop.is_empty() { "ninguna".to_string() } else { coop.join(",") }
                ));
                e.join(" ")
            },
        };
        let allow_software = std::env::var("AURALIS_GPU_ALLOW_SOFTWARE").as_deref() == Ok("1");
        if info.is_software() && !allow_software {
            return Err(GpuError::NoAdapter(format!(
                "solo hay una emulación por CPU ({}); AURALIS_GPU_ALLOW_SOFTWARE=1 la acepta para tests",
                info.name
            )));
        }
        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: adapter.limits().max_storage_buffer_binding_size,
            max_buffer_size: adapter.limits().max_buffer_size,
            // The training step binds four f32 buffers and the ints buffer.
            max_storage_buffers_per_shader_stage: adapter.limits().max_storage_buffers_per_shader_stage.min(8),
            // matmul_big keeps two 16×128 f32 tiles (16 KiB) in shared memory.
            max_compute_workgroup_storage_size: adapter.limits().max_compute_workgroup_storage_size.min(32 << 10),
            ..wgpu::Limits::downlevel_defaults()
        };
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("auralis"),
                required_limits: limits,
                ..Default::default()
            })
            .await
            .map_err(|e| GpuError::Device(e.to_string()))?;

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("matmul"),
            source: wgpu::ShaderSource::Wgsl(MATMUL_WGSL.into()),
        });
        let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("matmul"),
            entries: &[
                storage(0, true),
                storage(1, true),
                storage(2, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("matmul"),
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        let matmul = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("matmul"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Ok(Self { device, queue, info, matmul, layout })
    }

    pub fn info(&self) -> &GpuInfo {
        &self.info
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    fn storage_init(&self, data: &[f32], label: &str) -> wgpu::Buffer {
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (data.len().max(1) * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !data.is_empty() {
            self.queue.write_buffer(&buf, 0, bytemuck::cast_slice(data));
        }
        buf
    }

    /// Matrix product in the given form. Returns `rows × cols`, row-major.
    pub fn matmul(
        &self,
        form: MatmulForm,
        a: &[f32],
        b: &[f32],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Result<Vec<f32>, GpuError> {
        self.matmul_repeated(form, a, b, rows, inner, cols, 1)
    }

    /// Uploads once, runs the kernel `iters` times in one submission and
    /// reads back once. `iters = 1` is [`Self::matmul`]; larger values time
    /// the kernel without the host↔device copies (`auralis-gpu bench`).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_repeated(
        &self,
        form: MatmulForm,
        a: &[f32],
        b: &[f32],
        rows: usize,
        inner: usize,
        cols: usize,
        iters: u32,
    ) -> Result<Vec<f32>, GpuError> {
        let b_len = match form {
            MatmulForm::ABt => cols * inner,
            _ => inner * cols,
        };
        if a.len() != rows * inner || b.len() != b_len || rows == 0 || cols == 0 {
            return Err(GpuError::Shape);
        }
        let ba = self.storage_init(a, "a");
        let bb = self.storage_init(b, "b");
        let out_bytes = (rows * cols * 4) as u64;
        let bo = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let dims = [rows as u32, inner as u32, cols as u32, form.code()];
        let bd = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dims"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&bd, 0, bytemuck::cast_slice(&dims));
        let read = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("read"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("matmul"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ba.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: bb.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: bo.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: bd.as_entire_binding() },
            ],
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.matmul);
            pass.set_bind_group(0, &bind, &[]);
            for _ in 0..iters.max(1) {
                pass.dispatch_workgroups(
                    (cols as u32).div_ceil(GPU_TILE),
                    (rows as u32).div_ceil(GPU_TILE),
                    1,
                );
            }
        }
        enc.copy_buffer_to_buffer(&bo, 0, &read, 0, out_bytes);
        self.queue.submit([enc.finish()]);

        let slice = read.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        wait_gpu(&self.device)?;
        rx.recv()
            .map_err(|e| GpuError::Readback(e.to_string()))?
            .map_err(|e| GpuError::Readback(e.to_string()))?;
        let out = {
            let view = slice
                .get_mapped_range()
                .map_err(|e| GpuError::Readback(e.to_string()))?;
            bytemuck::cast_slice::<u8, f32>(&view).to_vec()
        };
        read.unmap();
        Ok(out)
    }
}

/// Exact CPU reference for any [`MatmulForm`], plus `Σ_k |a·b|` per cell for
/// the tolerance check.
pub fn matmul_cpu_reference(
    form: MatmulForm,
    a: &[f32],
    b: &[f32],
    rows: usize,
    inner: usize,
    cols: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut out = vec![0.0f32; rows * cols];
    let mut mag = vec![0.0f32; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            let (mut s, mut m) = (0.0f32, 0.0f32);
            for k in 0..inner {
                let av = match form {
                    MatmulForm::AtB => a[k * rows + i],
                    _ => a[i * inner + k],
                };
                let bv = match form {
                    MatmulForm::ABt => b[j * inner + k],
                    _ => b[k * cols + j],
                };
                s += av * bv;
                m += (av * bv).abs();
            }
            out[i * cols + j] = s;
            mag[i * cols + j] = m;
        }
    }
    (out, mag)
}
