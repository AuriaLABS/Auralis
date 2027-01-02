//! Reproducible reference training loop primitives.
//!
//! Foundation keeps the simple allocation-heavy path as the semantic reference.
//! Engine adds explicitly reusable workspaces and must remain equivalent to it.

use crate::batch::{
    backward_batch_into, backward_deterministic_batch_from_stream_into,
    backward_deterministic_batch_from_stream_parallel_into,
    deterministic_batch_from_stream,
};
use crate::experiment::Token;
use crate::metrics::EngineStepTiming;
use crate::model::{BackwardWorkspace, Gpt};
use crate::numeric::{explain, Diagnostics, Scan, Stage};
use crate::numeric_state::{fault_context, summarize_training_state, TrainingStateSummary};
use crate::optim::Optimizer;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrainConfig {
    pub seed: u64,
    pub batch_size: usize,
    pub gradient_accumulation_steps: usize,
    pub grad_clip_norm: f32,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            seed: 0xA11CE,
            batch_size: 4,
            gradient_accumulation_steps: 1,
            grad_clip_norm: 1.0,
        }
    }
}

impl TrainConfig {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.batch_size == 0 {
            return Err("batch_size must be positive");
        }
        if self.gradient_accumulation_steps == 0 {
            return Err("gradient_accumulation_steps must be positive");
        }
        if !self.grad_clip_norm.is_finite() || self.grad_clip_norm <= 0.0 {
            return Err("grad_clip_norm must be finite and positive");
        }
        Ok(())
    }

    pub fn effective_batch_size(&self) -> Result<usize, &'static str> {
        self.batch_size
            .checked_mul(self.gradient_accumulation_steps)
            .ok_or("effective batch size overflow")
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepMetrics {
    pub global_step: u64,
    pub loss: f32,
    pub grad_norm_before_clip: f32,
    pub grad_norm_after_clip: f32,
    pub grad_scale: f32,
    pub clip_applied: bool,
    pub tokens: usize,
    pub microbatches: usize,
    pub effective_batch_size: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct PreparedGrads {
    loss: f32,
    norm_before: f32,
    norm_after: f32,
    scale: f32,
    clip_applied: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TrainingDiagnosticsReport {
    pub loss: Scan,
    pub pre_optimizer: TrainingStateSummary,
    pub post_optimizer: TrainingStateSummary,
}

/// Reusable Engine buffers that sit outside the optimizer-step hot path.
///
/// Besides micro/sample gradients, Engine keeps a flat parameter mirror for
/// Adam and an opaque model backward workspace. All are initialized once and
/// reused across samples and optimizer steps.
#[derive(Debug)]
pub struct TrainWorkspace {
    micro_grads: Vec<f32>,
    sample_grads: Vec<f32>,
    params: Vec<f32>,
    backward: BackwardWorkspace,
    /// Workers del backward por ejemplo (E3, #89). Con 1 se usa la ruta serie
    /// de siempre; con más, cada worker tiene su buffer y su workspace.
    parallel_grads: Vec<Vec<f32>>,
    parallel_backward: Vec<BackwardWorkspace>,
    /// Workers asked for; the CPU buffers are rebuilt with them after
    /// [`TrainWorkspace::release_cpu_buffers`].
    threads: usize,
    /// Backward en GPU (#68), si se pidió con [`TrainWorkspace::use_gpu`].
    #[cfg(feature = "gpu")]
    gpu: Option<GpuBackward>,
}

/// GPU backward attached to a [`TrainWorkspace`]: same windows, same mean
/// minibatch gradient, computed by [`crate::gpu_train::GpuTrainer`] within its
/// declared tolerance. Clipping, the scheduler, the optimizer and checkpoints
/// stay on the CPU and are unchanged.
#[cfg(feature = "gpu")]
pub struct GpuBackward {
    ctx: crate::gpu_wgpu::GpuContext,
    trainer: Option<(usize, crate::gpu_train::GpuTrainer)>,
    /// The GPU holds the newer parameters and Adam moments (resident
    /// training): the host copies are stale until
    /// [`TrainWorkspace::sync_gpu_resident`].
    resident: bool,
}

#[cfg(feature = "gpu")]
impl std::fmt::Debug for GpuBackward {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GpuBackward({:?})", self.ctx.info().name)
    }
}

/// The GPU trainer for `batch`, built on first use or when the batch changes.
#[cfg(feature = "gpu")]
fn gpu_trainer_for<'a>(
    gpu: &'a mut GpuBackward,
    gpt: &Gpt,
    batch: usize,
) -> Result<&'a crate::gpu_train::GpuTrainer, &'static str> {
    if gpu.trainer.as_ref().map(|(b, _)| *b) != Some(batch) {
        if gpu.resident {
            return Err("gpu state is resident: sync it before changing the batch");
        }
        let options = crate::gpu_train::GpuTrainerOptions::default();
        let tune = options.bmm_direct.is_none();
        let mut trainer =
            crate::gpu_train::GpuTrainer::with_options(&gpu.ctx, gpt, batch, gpt.cfg.block, options).map_err(|e| {
                eprintln!("gpu | {e}");
                "gpu backward setup failed"
            })?;
        // The two attention kernels give the same bits: keep the faster one
        // here (AURALIS_GPU_BMM=direct|plain skips the timing).
        if tune {
            match trainer.autotune_bmm() {
                Ok((plain, direct, kept)) if plain > 0.0 => eprintln!(
                    "gpu | atención: bmm {:.1} ms, bmm_direct {:.1} ms por paso -> {}",
                    plain * 1e3,
                    direct * 1e3,
                    if kept { "bmm_direct" } else { "bmm" }
                ),
                Ok(_) => {}
                Err(e) => eprintln!("gpu | atención: no se pudo medir ({e}); sigue con bmm"),
            }
        }
        gpu.trainer = Some((batch, trainer));
    }
    Ok(&gpu.trainer.as_ref().expect("trainer just set").1)
}

/// Inputs and targets of a microbatch.
#[cfg(feature = "gpu")]
type Windows = (Vec<Vec<usize>>, Vec<Vec<usize>>);

/// A microbatch's windows: the same windows, in the same order, as the CPU path.
#[cfg(feature = "gpu")]
fn gpu_windows<T: Token>(
    gpt: &Gpt,
    train_tokens: &[T],
    cfg: TrainConfig,
    global_step: u64,
    stream_offset: u64,
) -> Result<Windows, &'static str> {
    let block = gpt.cfg.block;
    if cfg.batch_size == 0 {
        return Err("block and batch_size must be positive");
    }
    if train_tokens.len() <= block {
        return Err("not enough tokens for one next-token sequence");
    }
    let n_starts = train_tokens.len() - block;
    let mut inputs = Vec::with_capacity(cfg.batch_size);
    let mut targets = Vec::with_capacity(cfg.batch_size);
    for sample in 0..cfg.batch_size {
        let stream = stream_offset.checked_add(sample as u64).ok_or("batch stream overflow")?;
        let start = crate::experiment::deterministic_index(cfg.seed, global_step, stream, n_starts);
        inputs.push(T::ids(&train_tokens[start..start + block]).into_owned());
        targets.push(T::ids(&train_tokens[start + 1..start + block + 1]).into_owned());
    }
    Ok((inputs, targets))
}

/// One optimizer step with the parameters and Adam state resident on the GPU
/// (E4): the same windows, loss and clipping rule as [`train_step_reuse`],
/// with the gradient norm, clipping and Adam computed on the GPU. Only the
/// batch goes up and only the losses and the norm come back, so `gpt` and
/// `adam`'s moments go stale until [`TrainWorkspace::sync_gpu_resident`];
/// Adam's step counter and learning rate stay current on the host.
///
/// Requires [`TrainWorkspace::use_gpu`] and no gradient accumulation.
/// `grad_norm_after_clip` is `grad_norm_before_clip · grad_scale` rather than
/// a second norm. Tolerant like the GPU backward (docs/gpu.md).
#[cfg(feature = "gpu")]
pub fn train_step_gpu_resident<T: Token>(
    gpt: &Gpt,
    adam: &mut crate::optim::Adam,
    train_tokens: &[T],
    cfg: TrainConfig,
    global_step: u64,
    workspace: &mut TrainWorkspace,
) -> Result<StepMetrics, &'static str> {
    cfg.validate()?;
    if cfg.gradient_accumulation_steps != 1 {
        return Err("resident gpu training needs gradient_accumulation_steps = 1");
    }
    let effective_batch_size = cfg.effective_batch_size()?;
    let gpu = workspace.gpu.as_mut().ok_or("gpu backward not attached")?;
    let first = !gpu.resident;
    let trainer = gpu_trainer_for(gpu, gpt, cfg.batch_size)?;
    if first {
        let (_, _, m, v) = adam.export();
        trainer.upload_params(&gpt.collect_params()).map_err(|e| {
            eprintln!("gpu | {e}");
            "gpu parameter upload failed"
        })?;
        trainer.upload_optimizer(m, v).map_err(|e| {
            eprintln!("gpu | {e}");
            "gpu optimizer upload failed"
        })?;
    }
    let (inputs, targets) = gpu_windows(gpt, train_tokens, cfg, global_step, 0)?;
    let lr = adam.learning_rate();
    let config = adam.config();
    let (bias1, bias2) = adam.begin_external_step()?;
    let step = crate::gpu_train::GpuAdamStep {
        learning_rate: lr,
        beta1: config.beta1,
        beta2: config.beta2,
        eps: config.eps,
        bias1,
        bias2,
        clip: cfg.grad_clip_norm,
        prefix_len: u32::try_from(adam.prefix_lr_scale().0).map_err(|_| "learning-rate prefix too long")?,
        prefix_lr_scale: adam.prefix_lr_scale().1,
    };
    let result = trainer.train_step_resident(&inputs, &targets, step);
    // From the first submission on, the GPU holds the newer state.
    gpu.resident = true;
    let (loss, norm_before) = result.map_err(|e| {
        eprintln!("gpu | {e}");
        "gpu resident step failed"
    })?;
    if !loss.is_finite() || !norm_before.is_finite() {
        return Err("non-finite training state");
    }
    let scale = if norm_before > cfg.grad_clip_norm { cfg.grad_clip_norm / norm_before } else { 1.0 };
    make_metrics(
        gpt,
        cfg,
        global_step,
        effective_batch_size,
        PreparedGrads {
            loss,
            norm_before,
            norm_after: norm_before * scale,
            scale,
            clip_applied: scale < 1.0,
        },
    )
}

impl TrainWorkspace {
    /// Copies the parameters and Adam moments of resident GPU training back
    /// into `gpt`, `adam` and this workspace. A no-op when nothing is
    /// resident. Training can go on resident afterwards.
    #[cfg(feature = "gpu")]
    pub fn sync_gpu_resident(&mut self, gpt: &mut Gpt, adam: &mut crate::optim::Adam) -> Result<(), &'static str> {
        let Some(gpu) = self.gpu.as_ref() else { return Ok(()) };
        if !gpu.resident {
            return Ok(());
        }
        let (_, trainer) = gpu.trainer.as_ref().ok_or("resident gpu state without trainer")?;
        // In place: no host copies of the state (a 220 M model would need
        // several GB more at the end of every segment).
        let (m, v) = adam.moments_mut();
        if m.len() != self.params.len() || v.len() != self.params.len() {
            return Err("optimizer parameter/gradient/state length mismatch");
        }
        trainer.download_state_into(&mut self.params, m, v).map_err(|e| {
            eprintln!("gpu | {e}");
            "gpu state download failed"
        })?;
        if self.params.iter().any(|x| !x.is_finite()) {
            return Err("optimizer produced non-finite parameters");
        }
        gpt.write_params(&self.params);
        Ok(())
    }

    #[cfg(feature = "gpu")]
    /// Holdout evaluation of `gpt` on the GPU trainer of this workspace,
    /// with [`crate::eval::evaluate_tokens_batched`]: `None` when there is no
    /// trainer yet. The parameters of `gpt` are uploaded first, so they need
    /// not be the trainer's (sync resident training before calling). Within
    /// the GPU tolerance of the CPU evaluation (ADR 0002).
    pub fn evaluate_on_gpu<T: Token>(
        &mut self,
        gpt: &Gpt,
        tokens: &[T],
        max_windows: Option<usize>,
    ) -> Option<Result<crate::eval::EvalMetrics, String>> {
        let gpu = self.gpu.as_ref()?;
        let (_, trainer) = gpu.trainer.as_ref()?;
        if trainer.shape().1 != gpt.cfg.block {
            return None;
        }
        // Holdout splits are small (1 % of the corpus): their ids are copied
        // to `usize` for the evaluation.
        let tokens = T::ids(tokens);
        let run = || {
            trainer.upload_params(&gpt.collect_params()).map_err(|e| e.to_string())?;
            crate::eval::evaluate_tokens_batched(gpt, &tokens, max_windows, trainer.shape().0, |x, y| {
                trainer.sequence_losses(x, y).map_err(|e| e.to_string())
            })
        };
        Some(run())
    }

    /// Copies only the parameters of resident GPU training into `gpt` (to
    /// sample or evaluate mid-run); Adam's moments stay on the GPU and the
    /// state stays resident. A no-op when nothing is resident.
    #[cfg(feature = "gpu")]
    pub fn sync_gpu_resident_params(&mut self, gpt: &mut Gpt) -> Result<(), &'static str> {
        let Some(gpu) = self.gpu.as_ref() else { return Ok(()) };
        if !gpu.resident {
            return Ok(());
        }
        let (_, trainer) = gpu.trainer.as_ref().ok_or("resident gpu state without trainer")?;
        trainer.download_params_into(&mut self.params).map_err(|e| {
            eprintln!("gpu | {e}");
            "gpu parameter download failed"
        })?;
        if self.params.iter().any(|x| !x.is_finite()) {
            return Err("optimizer produced non-finite parameters");
        }
        gpt.write_params(&self.params);
        Ok(())
    }

    /// Workers según `AURALIS_THREADS` (por defecto 1), recortados a los
    /// núcleos disponibles. El número de workers no cambia ningún resultado.
    pub fn new(gpt: &Gpt) -> Self {
        Self::with_threads(gpt, crate::threads::effective_threads(None))
    }

    /// Como `new`, con un número fijo de workers (1..=`MAX_THREADS`), sin
    /// recortar a los núcleos: los tests comprueban así varios repartos.
    pub fn with_threads(gpt: &Gpt, threads: usize) -> Self {
        let params = gpt.collect_params();
        let param_count = params.len();
        let threads = threads.clamp(1, crate::threads::MAX_THREADS);
        let extra = if threads > 1 { threads } else { 0 };
        Self {
            micro_grads: vec![0.0; param_count],
            sample_grads: vec![0.0; param_count],
            params,
            backward: BackwardWorkspace::new(gpt),
            parallel_grads: (0..extra).map(|_| vec![0.0; param_count]).collect(),
            parallel_backward: (0..extra).map(|_| BackwardWorkspace::new(gpt)).collect(),
            threads,
            #[cfg(feature = "gpu")]
            gpu: None,
        }
    }

    /// Frees the CPU backward buffers (gradients and scratch of every
    /// worker: `2 + 2·workers` copies of the parameters; the serial
    /// backward workspace stays). Resident GPU
    /// training never touches them, and with 369 M parameters and 8
    /// workers they would take some 30 GB of host memory. A later CPU
    /// step rebuilds them ([`TrainWorkspace::ensure_cpu_buffers`]).
    pub fn release_cpu_buffers(&mut self) {
        self.micro_grads = Vec::new();
        self.sample_grads = Vec::new();
        self.parallel_grads = Vec::new();
        self.parallel_backward = Vec::new();
    }

    /// Rebuilds the CPU buffers if [`TrainWorkspace::release_cpu_buffers`]
    /// freed them; does nothing otherwise.
    pub(crate) fn ensure_cpu_buffers(&mut self, gpt: &Gpt) {
        if !self.micro_grads.is_empty() || self.params.is_empty() {
            return;
        }
        let n = self.params.len();
        let extra = if self.threads > 1 { self.threads } else { 0 };
        self.micro_grads = vec![0.0; n];
        self.sample_grads = vec![0.0; n];
        self.parallel_grads = (0..extra).map(|_| vec![0.0; n]).collect();
        self.parallel_backward = (0..extra).map(|_| BackwardWorkspace::new(gpt)).collect();
    }

    /// Computes every microbatch gradient on the GPU from now on (#68).
    /// Returns the adapter's description. Fails, without changing anything,
    /// if there is no GPU or the model is not the supported configuration.
    #[cfg(feature = "gpu")]
    pub fn use_gpu(&mut self, gpt: &Gpt) -> Result<crate::gpu_wgpu::GpuInfo, String> {
        let ctx = crate::gpu_wgpu::GpuContext::new().map_err(|e| e.to_string())?;
        // Refuses an unsupported model now, not at the first step, without
        // allocating: the real trainer comes at the first step.
        crate::gpu_train::GpuTrainer::supports(gpt).map_err(|e| e.to_string())?;
        let info = ctx.info().clone();
        self.gpu = Some(GpuBackward { ctx, trainer: None, resident: false });
        Ok(info)
    }

    /// `true` once [`TrainWorkspace::use_gpu`] succeeded.
    pub fn on_gpu(&self) -> bool {
        #[cfg(feature = "gpu")]
        {
            self.gpu.is_some()
        }
        #[cfg(not(feature = "gpu"))]
        {
            false
        }
    }

    #[cfg(feature = "gpu")]
    fn backward_micro_gpu<T: Token>(
        &mut self,
        gpt: &Gpt,
        train_tokens: &[T],
        cfg: TrainConfig,
        global_step: u64,
        stream_offset: u64,
    ) -> Result<f32, &'static str> {
        let block = gpt.cfg.block;
        let batch = cfg.batch_size;
        if batch == 0 {
            return Err("block and batch_size must be positive");
        }
        if train_tokens.len() <= block {
            return Err("not enough tokens for one next-token sequence");
        }
        let gpu = self.gpu.as_mut().ok_or("gpu backward not attached")?;
        if gpu.resident {
            return Err("gpu state is resident: sync it to the host first");
        }
        let trainer = gpu_trainer_for(gpu, gpt, batch)?;
        let (inputs, targets) = gpu_windows(gpt, train_tokens, cfg, global_step, stream_offset)?;
        trainer.upload_params(&gpt.collect_params()).map_err(|e| {
            eprintln!("gpu | {e}");
            "gpu parameter upload failed"
        })?;
        let (loss, grads) = trainer.loss_and_grads(&inputs, &targets).map_err(|e| {
            eprintln!("gpu | {e}");
            "gpu backward failed"
        })?;
        self.micro_grads.copy_from_slice(&grads);
        Ok(loss)
    }

    /// Workers que usa el backward de cada microbatch.
    pub fn threads(&self) -> usize {
        self.parallel_backward.len().max(1)
    }

    /// Gradiente medio de un microbatch en `micro_grads`. Idéntico bit a bit
    /// con 1 o N workers.
    pub(crate) fn backward_micro<T: Token>(
        &mut self,
        gpt: &Gpt,
        train_tokens: &[T],
        cfg: TrainConfig,
        global_step: u64,
        stream_offset: u64,
    ) -> Result<f32, &'static str> {
        #[cfg(feature = "gpu")]
        if self.gpu.is_some() {
            return self.backward_micro_gpu(gpt, train_tokens, cfg, global_step, stream_offset);
        }
        if self.parallel_backward.is_empty() {
            return backward_deterministic_batch_from_stream_into(
                gpt,
                train_tokens,
                gpt.cfg.block,
                cfg.batch_size,
                cfg.seed,
                global_step,
                stream_offset,
                &mut self.micro_grads,
                &mut self.sample_grads,
                &mut self.backward,
            );
        }
        backward_deterministic_batch_from_stream_parallel_into(
            gpt,
            train_tokens,
            gpt.cfg.block,
            cfg.batch_size,
            cfg.seed,
            global_step,
            stream_offset,
            &mut self.micro_grads,
            &mut self.parallel_grads,
            &mut self.parallel_backward,
        )
    }

    pub fn len(&self) -> usize {
        self.micro_grads.len()
    }

    /// Gradiente del último `backward_micro`.
    pub(crate) fn micro_grads(&self) -> &[f32] {
        &self.micro_grads
    }

    pub(crate) fn params_mut(&mut self) -> &mut [f32] {
        &mut self.params
    }

    /// The parameters the next step starts from (the optimizer's copy).
    pub fn params(&self) -> &[f32] {
        &self.params
    }

    /// Replaces the parameters the next step starts from with `params`, and
    /// writes them into `gpt`, keeping the optimizer's moments (DiLoCo's
    /// outer step, [`crate::diloco`]). With resident GPU training they are
    /// uploaded to the GPU too; the moments stay there.
    pub fn replace_params(&mut self, gpt: &mut Gpt, params: &[f32]) -> Result<(), &'static str> {
        if params.len() != self.params.len() {
            return Err("replace_params: wrong parameter count");
        }
        if params.iter().any(|x| !x.is_finite()) {
            return Err("replace_params: non-finite parameters");
        }
        self.params.copy_from_slice(params);
        gpt.write_params(params);
        #[cfg(feature = "gpu")]
        if let Some(gpu) = self.gpu.as_ref() {
            if gpu.resident {
                let (_, trainer) = gpu.trainer.as_ref().ok_or("resident gpu state without trainer")?;
                trainer.upload_params(params).map_err(|e| {
                    eprintln!("gpu | {e}");
                    "gpu parameter upload failed"
                })?;
            }
        }
        Ok(())
    }

    pub fn is_empty(&self) -> bool {
        self.micro_grads.is_empty()
    }

    pub(crate) fn matches(&self, gpt: &Gpt, param_count: usize) -> bool {
        self.micro_grads.len() == param_count
            && self.sample_grads.len() == param_count
            && self.params.len() == param_count
            && self.backward.matches(gpt)
            && self.parallel_grads.iter().all(|g| g.len() == param_count)
            && self.parallel_backward.iter().all(|w| w.matches(gpt))
    }
}

pub fn global_l2_norm(values: &[f32]) -> f32 {
    values
        .iter()
        .map(|x| (*x as f64) * (*x as f64))
        .sum::<f64>()
        .sqrt() as f32
}

/// Execute one optimizer step using deterministic microbatch accumulation.
///
/// This is the Foundation reference path. It intentionally materializes
/// batches and allocates scratch buffers so future Engine paths can be checked
/// against a simple implementation.
pub fn train_step(
    gpt: &mut Gpt,
    optimizer: &mut dyn Optimizer,
    train_tokens: &[usize],
    cfg: TrainConfig,
    global_step: u64,
    grads: &mut [f32],
) -> Result<StepMetrics, &'static str> {
    cfg.validate()?;
    let effective_batch_size = cfg.effective_batch_size()?;
    if grads.len() != gpt.collect_params().len() {
        return Err("gradient buffer has wrong size");
    }

    grads.fill(0.0);
    let mut micro_grads = vec![0.0f32; grads.len()];
    let mut loss_sum = 0.0f32;

    for micro in 0..cfg.gradient_accumulation_steps {
        let stream_offset = (micro as u64)
            .checked_mul(cfg.batch_size as u64)
            .ok_or("batch stream overflow")?;
        let batch = deterministic_batch_from_stream(
            train_tokens,
            gpt.cfg.block,
            cfg.batch_size,
            cfg.seed,
            global_step,
            stream_offset,
        )?;

        micro_grads.fill(0.0);
        loss_sum += backward_batch_into(gpt, &batch, &mut micro_grads)?;
        for (dst, src) in grads.iter_mut().zip(&micro_grads) {
            *dst += *src;
        }
    }

    finish_step(
        gpt,
        optimizer,
        cfg,
        global_step,
        effective_batch_size,
        grads,
        loss_sum,
    )
}

/// Engine optimizer step with reusable data/gradient/parameter buffers.
///
/// Data selection, example order, gradient accumulation order, clipping and
/// optimizer updates are identical to `train_step`. The only difference is memory
/// behavior: deterministic windows are borrowed directly from the token stream,
/// flat buffers are reused, model-structured gradients are reset in place, and
/// the optimizer updates a persistent flat parameter mirror.
pub fn train_step_reuse<T: Token>(
    gpt: &mut Gpt,
    optimizer: &mut dyn Optimizer,
    train_tokens: &[T],
    cfg: TrainConfig,
    global_step: u64,
    grads: &mut [f32],
    workspace: &mut TrainWorkspace,
) -> Result<StepMetrics, &'static str> {
    cfg.validate()?;
    let effective_batch_size = cfg.effective_batch_size()?;
    workspace.ensure_cpu_buffers(gpt);
    if !workspace.matches(gpt, grads.len()) {
        return Err("training workspace has wrong size or model config");
    }

    grads.fill(0.0);
    let mut loss_sum = 0.0f32;

    for micro in 0..cfg.gradient_accumulation_steps {
        let stream_offset = (micro as u64)
            .checked_mul(cfg.batch_size as u64)
            .ok_or("batch stream overflow")?;
        loss_sum += workspace.backward_micro(gpt, train_tokens, cfg, global_step, stream_offset)?;
        for (dst, src) in grads.iter_mut().zip(&workspace.micro_grads) {
            *dst += *src;
        }
    }

    finish_step_with_params(
        gpt,
        optimizer,
        cfg,
        global_step,
        effective_batch_size,
        grads,
        loss_sum,
        &mut workspace.params,
    )
}

pub fn train_step_reuse_timing<T: Token>(
    gpt: &mut Gpt,
    optimizer: &mut dyn Optimizer,
    train_tokens: &[T],
    cfg: TrainConfig,
    global_step: u64,
    grads: &mut [f32],
    workspace: &mut TrainWorkspace,
    enabled: bool,
) -> Result<(StepMetrics, Option<EngineStepTiming>), &'static str> {
    if !enabled {
        return train_step_reuse(
            gpt, optimizer, train_tokens, cfg, global_step, grads, workspace,
        )
        .map(|metrics| (metrics, None));
    }
    train_step_reuse_timed(
        gpt, optimizer, train_tokens, cfg, global_step, grads, workspace,
    )
    .map(|(metrics, timing)| (metrics, Some(timing)))
}
fn current_rss_kib() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/self/status").ok()?;
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                return rest.split_whitespace().find_map(|part| part.parse().ok());
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Opt-in Engine step timing. The production timing-off path remains
/// train_step_reuse and is intentionally unchanged.
pub fn train_step_reuse_timed<T: Token>(
    gpt: &mut Gpt,
    optimizer: &mut dyn Optimizer,
    train_tokens: &[T],
    cfg: TrainConfig,
    global_step: u64,
    grads: &mut [f32],
    workspace: &mut TrainWorkspace,
) -> Result<(StepMetrics, EngineStepTiming), &'static str> {
    cfg.validate()?;
    let effective_batch_size = cfg.effective_batch_size()?;
    workspace.ensure_cpu_buffers(gpt);
    if !workspace.matches(gpt, grads.len()) {
        return Err("training workspace has wrong size or model config");
    }

    let total_start = Instant::now();
    grads.fill(0.0);
    let mut loss_sum = 0.0f32;

    let backward_start = Instant::now();
    for micro in 0..cfg.gradient_accumulation_steps {
        let stream_offset = (micro as u64)
            .checked_mul(cfg.batch_size as u64)
            .ok_or("batch stream overflow")?;
        loss_sum += workspace.backward_micro(gpt, train_tokens, cfg, global_step, stream_offset)?;
        for (dst, src) in grads.iter_mut().zip(&workspace.micro_grads) {
            *dst += *src;
        }
    }
    let backward_accum_ns = backward_start.elapsed().as_nanos() as u64;

    let grad_start = Instant::now();
    let prepared = prepare_grads(cfg, grads, loss_sum)?;
    let grad_process_ns = grad_start.elapsed().as_nanos() as u64;

    let optimizer_start = Instant::now();
    optimizer.update(&mut workspace.params, grads)?;
    if workspace.params.iter().any(|x| !x.is_finite()) {
        return Err("optimizer produced non-finite parameters");
    }
    let optimizer_ns = optimizer_start.elapsed().as_nanos() as u64;

    let writeback_start = Instant::now();
    gpt.write_params(&workspace.params);
    let writeback_ns = writeback_start.elapsed().as_nanos() as u64;

    let metrics = make_metrics(
        gpt,
        cfg,
        global_step,
        effective_batch_size,
        prepared,
    )?;
    let total_ns = total_start.elapsed().as_nanos() as u64;

    Ok((
        metrics,
        EngineStepTiming {
            schema_version: EngineStepTiming::SCHEMA_VERSION,
            global_step,
            tokens: metrics.tokens,
            total_ns,
            backward_accum_ns,
            grad_process_ns,
            optimizer_ns,
            writeback_ns,
            data_ns: None,
            checkpoint_ns: None,
            rss_kib: current_rss_kib(),
            alloc_calls: None,
            alloc_bytes: None,
        },
    ))
}
/// Opt-in Engine training step with numerical diagnostics.
///
/// The existing `train_step_reuse` remains the production diagnostics-off path
/// unchanged. Passing `Diagnostics::off()` here delegates directly to that
/// path. Enabled mode checks loss first, then gradients/parameters/optimizer state
/// before and after the optimizer update, and returns contextual first-fault
/// errors without changing arithmetic on clean runs.
pub fn train_step_reuse_diagnostics<T: Token>(
    gpt: &mut Gpt,
    optimizer: &mut dyn Optimizer,
    train_tokens: &[T],
    cfg: TrainConfig,
    global_step: u64,
    grads: &mut [f32],
    workspace: &mut TrainWorkspace,
    diagnostics: Diagnostics,
) -> Result<(StepMetrics, Option<TrainingDiagnosticsReport>), String> {
    if !diagnostics.enabled {
        let metrics = train_step_reuse(
            gpt,
            optimizer,
            train_tokens,
            cfg,
            global_step,
            grads,
            workspace,
        )
        .map_err(str::to_string)?;
        return Ok((metrics, None));
    }

    cfg.validate().map_err(str::to_string)?;
    let effective_batch_size = cfg.effective_batch_size().map_err(str::to_string)?;
    if !workspace.matches(gpt, grads.len()) {
        return Err("training workspace has wrong size or model config".into());
    }

    grads.fill(0.0);
    let mut loss_sum = 0.0f32;
    for micro in 0..cfg.gradient_accumulation_steps {
        let stream_offset = (micro as u64)
            .checked_mul(cfg.batch_size as u64)
            .ok_or_else(|| "batch stream overflow".to_string())?;
        loss_sum += workspace.backward_micro(gpt, train_tokens, cfg, global_step, stream_offset)
        .map_err(str::to_string)?;
        for (dst, src) in grads.iter_mut().zip(&workspace.micro_grads) {
            *dst += *src;
        }
    }

    let inv_accum = 1.0 / cfg.gradient_accumulation_steps as f32;
    let raw_loss = loss_sum * inv_accum;
    let loss_values = [raw_loss];
    let loss_scan = diagnostics
        .scan(&loss_values)
        .expect("enabled diagnostics must return a scan");
    if !loss_scan.is_finite() {
        return Err(explain(Stage::Loss, "loss", &loss_scan));
    }

    let optimizer_before = optimizer.diagnostics();
    let pre_optimizer = summarize_training_state(
        diagnostics,
        grads,
        &workspace.params,
        optimizer_before.first,
        optimizer_before.second,
    )
    .expect("enabled diagnostics must summarize state");
    if let Some(context) = fault_context(&pre_optimizer) {
        return Err(context);
    }

    let prepared = prepare_grads(cfg, grads, loss_sum).map_err(str::to_string)?;

    optimizer.update(&mut workspace.params, grads)?;

    let optimizer_after = optimizer.diagnostics();
    let post_optimizer = summarize_training_state(
        diagnostics,
        grads,
        &workspace.params,
        optimizer_after.first,
        optimizer_after.second,
    )
    .expect("enabled diagnostics must summarize state");
    if let Some(context) = fault_context(&post_optimizer) {
        return Err(context);
    }

    gpt.write_params(&workspace.params);
    let metrics = make_metrics(
        gpt,
        cfg,
        global_step,
        effective_batch_size,
        prepared,
    )
    .map_err(str::to_string)?;

    Ok((
        metrics,
        Some(TrainingDiagnosticsReport {
            loss: loss_scan,
            pre_optimizer,
            post_optimizer,
        }),
    ))
}

fn prepare_grads(
    cfg: TrainConfig,
    grads: &mut [f32],
    loss_sum: f32,
) -> Result<PreparedGrads, &'static str> {
    let inv_accum = 1.0 / cfg.gradient_accumulation_steps as f32;
    for g in grads.iter_mut() {
        *g *= inv_accum;
    }
    let loss = loss_sum * inv_accum;

    let norm_before = global_l2_norm(grads);
    if !loss.is_finite() || !norm_before.is_finite() {
        return Err("non-finite training state");
    }

    let scale = if norm_before > cfg.grad_clip_norm {
        cfg.grad_clip_norm / norm_before
    } else {
        1.0
    };
    let clip_applied = scale < 1.0;
    if clip_applied {
        for g in grads.iter_mut() {
            *g *= scale;
        }
    }
    let norm_after = if clip_applied {
        global_l2_norm(grads)
    } else {
        norm_before
    };
    if !norm_after.is_finite() {
        return Err("non-finite clipped gradients");
    }

    Ok(PreparedGrads {
        loss,
        norm_before,
        norm_after,
        scale,
        clip_applied,
    })
}

fn make_metrics(
    gpt: &Gpt,
    cfg: TrainConfig,
    global_step: u64,
    effective_batch_size: usize,
    prepared: PreparedGrads,
) -> Result<StepMetrics, &'static str> {
    let tokens = effective_batch_size
        .checked_mul(gpt.cfg.block)
        .ok_or("processed token count overflow")?;

    Ok(StepMetrics {
        global_step,
        loss: prepared.loss,
        grad_norm_before_clip: prepared.norm_before,
        grad_norm_after_clip: prepared.norm_after,
        grad_scale: prepared.scale,
        clip_applied: prepared.clip_applied,
        tokens,
        microbatches: cfg.gradient_accumulation_steps,
        effective_batch_size,
    })
}

fn finish_step(
    gpt: &mut Gpt,
    optimizer: &mut dyn Optimizer,
    cfg: TrainConfig,
    global_step: u64,
    effective_batch_size: usize,
    grads: &mut [f32],
    loss_sum: f32,
) -> Result<StepMetrics, &'static str> {
    let prepared = prepare_grads(cfg, grads, loss_sum)?;

    let mut params = gpt.collect_params();
    optimizer.update(&mut params, grads)?;
    if params.iter().any(|x| !x.is_finite()) {
        return Err("optimizer produced non-finite parameters");
    }
    gpt.write_params(&params);

    make_metrics(
        gpt,
        cfg,
        global_step,
        effective_batch_size,
        prepared,
    )
}

pub(crate) fn finish_step_with_params(
    gpt: &mut Gpt,
    optimizer: &mut dyn Optimizer,
    cfg: TrainConfig,
    global_step: u64,
    effective_batch_size: usize,
    grads: &mut [f32],
    loss_sum: f32,
    params: &mut [f32],
) -> Result<StepMetrics, &'static str> {
    let prepared = prepare_grads(cfg, grads, loss_sum)?;

    optimizer.update(params, grads)?;
    if params.iter().any(|x| !x.is_finite()) {
        return Err("optimizer produced non-finite parameters");
    }
    gpt.write_params(params);

    make_metrics(
        gpt,
        cfg,
        global_step,
        effective_batch_size,
        prepared,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Config;
    use crate::optim::{Adam, OptimizerDiagnostics, OptimizerId};
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    struct RecordingOptimizer {
        learning_rate: f32,
        updates: u64,
        parameter_count: usize,
        empty: Vec<f32>,
    }

    impl RecordingOptimizer {
        fn new(parameter_count: usize, learning_rate: f32) -> Self {
            Self {
                learning_rate,
                updates: 0,
                parameter_count,
                empty: Vec::new(),
            }
        }
    }

    impl Optimizer for RecordingOptimizer {
        fn id(&self) -> OptimizerId {
            OptimizerId::Adam
        }

        fn learning_rate(&self) -> f32 {
            self.learning_rate
        }

        fn set_learning_rate(&mut self, learning_rate: f32) -> Result<(), &'static str> {
            self.learning_rate = learning_rate;
            Ok(())
        }

        fn global_step(&self) -> u64 {
            self.updates
        }

        fn parameter_count(&self) -> usize {
            self.parameter_count
        }

        fn config_fingerprint(&self) -> u64 {
            0xfeed
        }

        fn state_fingerprint(&self) -> u64 {
            self.updates
        }

        fn diagnostics(&self) -> OptimizerDiagnostics<'_> {
            OptimizerDiagnostics {
                first_name: "mock_state_1",
                first: &self.empty,
                second_name: "mock_state_2",
                second: &self.empty,
            }
        }

        fn update(
            &mut self,
            parameters: &mut [f32],
            gradients: &[f32],
        ) -> Result<(), &'static str> {
            if parameters.len() != gradients.len() || parameters.len() != self.parameter_count {
                return Err("mock optimizer size mismatch");
            }
            for (parameter, gradient) in parameters.iter_mut().zip(gradients) {
                *parameter -= self.learning_rate * gradient;
            }
            self.updates += 1;
            Ok(())
        }
    }

    #[test]
    fn reference_training_accepts_non_adam_optimizer_through_boundary() {
        let mut gpt = model(6001);
        let n = gpt.collect_params().len();
        let mut optimizer = RecordingOptimizer::new(n, 1e-3);
        let mut grads = vec![0.0; n];
        let tokens: Vec<usize> = (0..256).map(|i| i % gpt.cfg.vocab).collect();
        let cfg = TrainConfig {
            seed: 44,
            batch_size: 1,
            gradient_accumulation_steps: 1,
            grad_clip_norm: 1.0,
        };

        let metrics =
            train_step(&mut gpt, &mut optimizer, &tokens, cfg, 0, &mut grads).unwrap();
        assert_eq!(optimizer.global_step(), 1);
        assert_eq!(metrics.global_step, 0);
        assert!(metrics.loss.is_finite());
    }

    fn model(seed: u64) -> Gpt {
        let cfg = Config {
            vocab: 7,
            n_embd: 8,
            n_head: 2,
            n_layer: 1,
            block: 4,
            n_ff: 16,
        };
        let mut rng = StdRng::seed_from_u64(seed);
        Gpt::new(cfg, &mut rng)
    }

    fn cfg(seed: u64, batch_size: usize) -> TrainConfig {
        TrainConfig {
            seed,
            batch_size,
            gradient_accumulation_steps: 1,
            grad_clip_norm: 1.0,
        }
    }

    /// Entrena `steps` pasos con `threads` workers y devuelve parámetros,
    /// gradientes, momentos de Adam y pérdidas por paso.
    fn run_with_threads(
        threads: usize,
        batch_size: usize,
        accum: usize,
        steps: u64,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<u32>) {
        let mut gpt = model(4242);
        let tokens: Vec<usize> = (0..160).map(|i| (i * 5 + i / 7) % 7).collect();
        let cfg = TrainConfig {
            seed: 4243,
            batch_size,
            gradient_accumulation_steps: accum,
            grad_clip_norm: 1.0,
        };
        let n = gpt.collect_params().len();
        let mut adam = Adam::new(n, 3e-3);
        let mut grads = vec![0.0; n];
        let mut workspace = TrainWorkspace::with_threads(&gpt, threads);
        assert_eq!(workspace.threads(), threads);
        let mut losses = Vec::new();
        for step in 0..steps {
            let metrics = train_step_reuse(
                &mut gpt, &mut adam, &tokens, cfg, step, &mut grads, &mut workspace,
            )
            .unwrap();
            losses.push(metrics.loss.to_bits());
        }
        let (_, _, m, v) = adam.export();
        (gpt.collect_params(), grads, m.to_vec(), v.to_vec(), losses)
    }

    #[test]
    fn parallel_batch_backward_is_bitwise_identical_to_serial() {
        // Lotes que no son múltiplo de los workers, más workers que ejemplos
        // y acumulación de microbatches.
        for &(batch, accum) in &[(5, 1), (2, 1), (4, 3)] {
            let serial = run_with_threads(1, batch, accum, 6);
            for threads in [2, 3, 4, 8] {
                let parallel = run_with_threads(threads, batch, accum, 6);
                assert_eq!(parallel.4, serial.4, "loss bits batch={batch} accum={accum} threads={threads}");
                assert_eq!(parallel.1, serial.1, "grads batch={batch} accum={accum} threads={threads}");
                assert_eq!(parallel.0, serial.0, "params batch={batch} accum={accum} threads={threads}");
                assert_eq!(parallel.2, serial.2, "adam m batch={batch} threads={threads}");
                assert_eq!(parallel.3, serial.3, "adam v batch={batch} threads={threads}");
            }
        }
    }

    #[test]
    fn parallel_workspace_matches_the_reference_train_step() {
        let mut reference = model(91);
        let mut observed = reference.clone();
        let tokens: Vec<usize> = (0..128).map(|i| (i * 3 + 1) % 7).collect();
        let cfg = TrainConfig {
            seed: 92,
            batch_size: 6,
            gradient_accumulation_steps: 2,
            grad_clip_norm: 1.0,
        };
        let n = reference.collect_params().len();
        let mut adam_reference = Adam::new(n, 1e-3);
        let mut adam_observed = Adam::new(n, 1e-3);
        let mut grads_reference = vec![0.0; n];
        let mut grads_observed = vec![0.0; n];
        let mut workspace = TrainWorkspace::with_threads(&observed, 3);
        for step in 0..3 {
            let a = train_step(&mut reference, &mut adam_reference, &tokens, cfg, step, &mut grads_reference).unwrap();
            let b = train_step_reuse(&mut observed, &mut adam_observed, &tokens, cfg, step, &mut grads_observed, &mut workspace).unwrap();
            assert_eq!(a, b);
        }
        assert_eq!(grads_observed, grads_reference);
        assert_eq!(observed.collect_params(), reference.collect_params());
    }

    #[test]
    fn parallel_workspace_serves_timed_and_diagnostics_paths() {
        let mut serial = model(501);
        let mut timed = serial.clone();
        let mut diag = serial.clone();
        let tokens: Vec<usize> = (0..96).map(|i| (i * 4 + 3) % 7).collect();
        let cfg = cfg(502, 3);
        let n = serial.collect_params().len();
        let (mut a1, mut a2, mut a3) = (Adam::new(n, 1e-3), Adam::new(n, 1e-3), Adam::new(n, 1e-3));
        let (mut g1, mut g2, mut g3) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let mut w1 = TrainWorkspace::with_threads(&serial, 1);
        let mut w2 = TrainWorkspace::with_threads(&timed, 2);
        let mut w3 = TrainWorkspace::with_threads(&diag, 3);
        let m1 = train_step_reuse(&mut serial, &mut a1, &tokens, cfg, 0, &mut g1, &mut w1).unwrap();
        let (m2, _) = train_step_reuse_timed(&mut timed, &mut a2, &tokens, cfg, 0, &mut g2, &mut w2).unwrap();
        let (m3, _) = train_step_reuse_diagnostics(&mut diag, &mut a3, &tokens, cfg, 0, &mut g3, &mut w3, Diagnostics::on()).unwrap();
        assert_eq!(m1, m2);
        assert_eq!(m1, m3);
        assert_eq!(g1, g2);
        assert_eq!(g1, g3);
        assert_eq!(serial.collect_params(), timed.collect_params());
        assert_eq!(serial.collect_params(), diag.collect_params());
    }

    #[test]
    fn workspace_threads_are_clamped() {
        let gpt = model(1);
        assert_eq!(TrainWorkspace::with_threads(&gpt, 0).threads(), 1);
        assert_eq!(TrainWorkspace::with_threads(&gpt, 1).threads(), 1);
        assert_eq!(
            TrainWorkspace::with_threads(&gpt, 99).threads(),
            crate::threads::MAX_THREADS
        );
    }

    #[test]
    fn timing_off_wrapper_delegates_to_exact_reuse_path() {
        let mut reference = model(811);
        let mut observed = reference.clone();
        let tokens: Vec<usize> = (0..96).map(|i| (i * 3 + 2) % 7).collect();
        let cfg = cfg(812, 2);
        let n = reference.collect_params().len();
        let mut adam_reference = Adam::new(n, 1e-3);
        let mut adam_observed = Adam::new(n, 1e-3);
        let mut grads_reference = vec![0.0; n];
        let mut grads_observed = vec![0.0; n];
        let mut workspace_reference = TrainWorkspace::new(&reference);
        let mut workspace_observed = TrainWorkspace::new(&observed);

        let metrics_reference = train_step_reuse(
            &mut reference, &mut adam_reference, &tokens, cfg, 0,
            &mut grads_reference, &mut workspace_reference,
        ).unwrap();
        let (metrics_observed, timing) = train_step_reuse_timing(
            &mut observed, &mut adam_observed, &tokens, cfg, 0,
            &mut grads_observed, &mut workspace_observed, false,
        ).unwrap();

        assert!(timing.is_none());
        assert_eq!(metrics_observed, metrics_reference);
        assert_eq!(grads_observed, grads_reference);
        assert_eq!(observed.collect_params(), reference.collect_params());
        assert_eq!(adam_observed.export().1, adam_reference.export().1);
        assert_eq!(adam_observed.export().2, adam_reference.export().2);
        assert_eq!(adam_observed.export().3, adam_reference.export().3);
    }
    #[test]
    fn timed_path_preserves_clean_training_state_exactly() {
        let mut reference = model(912);
        let mut observed = reference.clone();
        let tokens: Vec<usize> = (0..96).map(|i| (i * 5 + 1) % 7).collect();
        let cfg = cfg(913, 2);
        let n = reference.collect_params().len();
        let mut adam_reference = Adam::new(n, 1e-3);
        let mut adam_observed = Adam::new(n, 1e-3);
        let mut grads_reference = vec![0.0; n];
        let mut grads_observed = vec![0.0; n];
        let mut workspace_reference = TrainWorkspace::new(&reference);
        let mut workspace_observed = TrainWorkspace::new(&observed);

        let metrics_reference = train_step_reuse(
            &mut reference,
            &mut adam_reference,
            &tokens,
            cfg,
            0,
            &mut grads_reference,
            &mut workspace_reference,
        )
        .unwrap();
        let (metrics_observed, timing) = train_step_reuse_timed(
            &mut observed,
            &mut adam_observed,
            &tokens,
            cfg,
            0,
            &mut grads_observed,
            &mut workspace_observed,
        )
        .unwrap();

        assert_eq!(metrics_observed, metrics_reference);
        assert_eq!(grads_observed, grads_reference);
        assert_eq!(observed.collect_params(), reference.collect_params());
        assert_eq!(adam_observed.export().1, adam_reference.export().1);
        assert_eq!(adam_observed.export().2, adam_reference.export().2);
        assert_eq!(adam_observed.export().3, adam_reference.export().3);
        assert_eq!(timing.schema_version, EngineStepTiming::SCHEMA_VERSION);
        assert_eq!(timing.global_step, 0);
        assert_eq!(timing.tokens, metrics_observed.tokens);
        assert!(timing.known_phase_ns() <= timing.total_ns);
        assert!(timing.data_ns.is_none());
        assert!(timing.checkpoint_ns.is_none());
        assert!(timing.alloc_calls.is_none());
        assert!(timing.alloc_bytes.is_none());
    }
    #[test]
    fn diagnostics_off_delegates_to_exact_reuse_path() {
        let mut reference = model(123);
        let mut observed = reference.clone();
        let tokens: Vec<usize> = (0..96).map(|i| (i * 3 + 1) % 7).collect();
        let cfg = cfg(456, 2);
        let n = reference.collect_params().len();
        let mut adam_reference = Adam::new(n, 1e-3);
        let mut adam_observed = Adam::new(n, 1e-3);
        let mut grads_reference = vec![0.0; n];
        let mut grads_observed = vec![0.0; n];
        let mut workspace_reference = TrainWorkspace::new(&reference);
        let mut workspace_observed = TrainWorkspace::new(&observed);

        let metrics_reference = train_step_reuse(
            &mut reference,
            &mut adam_reference,
            &tokens,
            cfg,
            0,
            &mut grads_reference,
            &mut workspace_reference,
        )
        .unwrap();
        let (metrics_observed, report) = train_step_reuse_diagnostics(
            &mut observed,
            &mut adam_observed,
            &tokens,
            cfg,
            0,
            &mut grads_observed,
            &mut workspace_observed,
            Diagnostics::off(),
        )
        .unwrap();

        assert!(report.is_none());
        assert_eq!(metrics_observed, metrics_reference);
        assert_eq!(grads_observed, grads_reference);
        assert_eq!(observed.collect_params(), reference.collect_params());
        assert_eq!(adam_observed.export().1, adam_reference.export().1);
        assert_eq!(adam_observed.export().2, adam_reference.export().2);
        assert_eq!(adam_observed.export().3, adam_reference.export().3);
    }

    #[test]
    fn diagnostics_on_preserves_clean_training_state_exactly() {
        let mut reference = model(321);
        let mut observed = reference.clone();
        let tokens: Vec<usize> = (0..96).map(|i| (i * 5 + 2) % 7).collect();
        let cfg = cfg(654, 2);
        let n = reference.collect_params().len();
        let mut adam_reference = Adam::new(n, 1e-3);
        let mut adam_observed = Adam::new(n, 1e-3);
        let mut grads_reference = vec![0.0; n];
        let mut grads_observed = vec![0.0; n];
        let mut workspace_reference = TrainWorkspace::new(&reference);
        let mut workspace_observed = TrainWorkspace::new(&observed);

        let metrics_reference = train_step_reuse(
            &mut reference,
            &mut adam_reference,
            &tokens,
            cfg,
            0,
            &mut grads_reference,
            &mut workspace_reference,
        )
        .unwrap();
        let (metrics_observed, report) = train_step_reuse_diagnostics(
            &mut observed,
            &mut adam_observed,
            &tokens,
            cfg,
            0,
            &mut grads_observed,
            &mut workspace_observed,
            Diagnostics::on(),
        )
        .unwrap();

        let report = report.expect("diagnostics enabled");
        assert!(report.loss.is_finite());
        assert!(report.pre_optimizer.first_fault().is_none());
        assert!(report.post_optimizer.first_fault().is_none());
        assert_eq!(metrics_observed, metrics_reference);
        assert_eq!(grads_observed, grads_reference);
        assert_eq!(observed.collect_params(), reference.collect_params());
        assert_eq!(adam_observed.export().1, adam_reference.export().1);
        assert_eq!(adam_observed.export().2, adam_reference.export().2);
        assert_eq!(adam_observed.export().3, adam_reference.export().3);
    }

    #[test]
    fn diagnostics_reject_corrupt_adam_state_before_optimizer() {
        let mut gpt = model(777);
        let tokens: Vec<usize> = (0..96).map(|i| (i * 2 + 3) % 7).collect();
        let cfg = cfg(999, 2);
        let n = gpt.collect_params().len();
        let mut m = vec![0.0; n];
        m[3] = f32::NAN;
        let mut adam = Adam::from_state(1e-3, 0, m, vec![0.0; n]);
        let mut grads = vec![0.0; n];
        let mut workspace = TrainWorkspace::new(&gpt);

        let error = train_step_reuse_diagnostics(
            &mut gpt,
            &mut adam,
            &tokens,
            cfg,
            0,
            &mut grads,
            &mut workspace,
            Diagnostics::on(),
        )
        .unwrap_err();

        assert!(error.contains("adam_m"));
        assert!(error.contains("NaN"));
        assert_eq!(
            adam.global_step(),
            0,
            "pre-optimizer fault must stop before optimizer update"
        );
    }

    #[test]
    fn same_seed_state_and_step_produce_identical_update() {
        let mut a = model(9);
        let mut b = model(9);
        assert_eq!(a.collect_params(), b.collect_params());
        let tokens: Vec<usize> = (0..80).map(|i| i % 7).collect();
        let cfg = cfg(1234, 3);
        let n = a.collect_params().len();
        let mut adam_a = Adam::new(n, 3e-3);
        let mut adam_b = Adam::new(n, 3e-3);
        let mut ga = vec![0.0; n];
        let mut gb = vec![0.0; n];
        let ma = train_step(&mut a, &mut adam_a, &tokens, cfg, 0, &mut ga).unwrap();
        let mb = train_step(&mut b, &mut adam_b, &tokens, cfg, 0, &mut gb).unwrap();
        assert_eq!(ma, mb);
        assert_eq!(ga, gb);
        assert_eq!(a.collect_params(), b.collect_params());
        assert_eq!(adam_a.export().1, adam_b.export().1);
    }

    #[test]
    fn different_global_step_selects_a_different_training_batch() {
        let mut a = model(12);
        let mut b = a.clone();
        let tokens: Vec<usize> = (0..100).map(|i| (i * 3) % 7).collect();
        let cfg = cfg(88, 4);
        let n = a.collect_params().len();
        let mut adam_a = Adam::new(n, 1e-3);
        let mut adam_b = Adam::new(n, 1e-3);
        let mut ga = vec![0.0; n];
        let mut gb = vec![0.0; n];
        train_step(&mut a, &mut adam_a, &tokens, cfg, 0, &mut ga).unwrap();
        train_step(&mut b, &mut adam_b, &tokens, cfg, 1, &mut gb).unwrap();
        assert_ne!(ga, gb);
        assert_ne!(a.collect_params(), b.collect_params());
    }

    #[test]
    fn clipping_disabled_threshold_preserves_normalized_gradients() {
        let cfg = TrainConfig {
            seed: 1,
            batch_size: 1,
            gradient_accumulation_steps: 2,
            grad_clip_norm: f32::MAX,
        };
        let mut grads = vec![6.0, 8.0];
        let prepared = prepare_grads(cfg, &mut grads, 4.0).unwrap();
        assert_eq!(prepared.loss, 2.0);
        assert_eq!(grads, vec![3.0, 4.0]);
        assert_eq!(prepared.norm_before, 5.0);
        assert_eq!(prepared.norm_after, 5.0);
        assert_eq!(prepared.scale, 1.0);
        assert!(!prepared.clip_applied);
    }

    #[test]
    fn clipping_reports_pre_post_norm_and_applied_scale() {
        let cfg = TrainConfig {
            seed: 1,
            batch_size: 1,
            gradient_accumulation_steps: 1,
            grad_clip_norm: 2.5,
        };
        let mut grads = vec![3.0, 4.0];
        let prepared = prepare_grads(cfg, &mut grads, 1.0).unwrap();
        assert!((prepared.norm_before - 5.0).abs() < 1e-6);
        assert!((prepared.norm_after - 2.5).abs() < 1e-5);
        assert!((prepared.scale - 0.5).abs() < 1e-6);
        assert!(prepared.clip_applied);
        assert!((grads[0] - 1.5).abs() < 1e-6);
        assert!((grads[1] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn clipping_rejects_non_finite_before_update() {
        let cfg = TrainConfig::default();
        let mut grads = vec![1.0, f32::INFINITY];
        assert_eq!(
            prepare_grads(cfg, &mut grads, 1.0),
            Err("non-finite training state")
        );
    }

    #[test]
    fn clipping_never_increases_gradient_norm() {
        let mut gpt = model(77);
        let tokens: Vec<usize> = (0..60).map(|i| i % 7).collect();
        let cfg = TrainConfig {
            seed: 5,
            batch_size: 2,
            gradient_accumulation_steps: 1,
            grad_clip_norm: 1e-4,
        };
        let n = gpt.collect_params().len();
        let mut adam = Adam::new(n, 1e-3);
        let mut grads = vec![0.0; n];
        let m = train_step(&mut gpt, &mut adam, &tokens, cfg, 0, &mut grads).unwrap();
        assert!(m.grad_norm_before_clip >= global_l2_norm(&grads));
        assert!(global_l2_norm(&grads) <= cfg.grad_clip_norm * 1.001);
        assert!(m.grad_scale <= 1.0);
    }

    #[test]
    fn accumulation_matches_one_larger_effective_batch() {
        let mut accumulated = model(41);
        let mut reference = accumulated.clone();
        let tokens: Vec<usize> = (0..120).map(|i| (i * 5 + 1) % 7).collect();
        let n = accumulated.collect_params().len();
        let mut adam_acc = Adam::new(n, 1e-3);
        let mut adam_ref = Adam::new(n, 1e-3);
        let mut g_acc = vec![0.0; n];
        let mut g_ref = vec![0.0; n];

        let acc_cfg = TrainConfig {
            seed: 9001,
            batch_size: 2,
            gradient_accumulation_steps: 3,
            grad_clip_norm: 1000.0,
        };
        let ref_cfg = TrainConfig {
            seed: 9001,
            batch_size: 6,
            gradient_accumulation_steps: 1,
            grad_clip_norm: 1000.0,
        };

        let a = train_step(
            &mut accumulated,
            &mut adam_acc,
            &tokens,
            acc_cfg,
            7,
            &mut g_acc,
        )
        .unwrap();
        let b = train_step(
            &mut reference,
            &mut adam_ref,
            &tokens,
            ref_cfg,
            7,
            &mut g_ref,
        )
        .unwrap();

        assert_eq!(a.effective_batch_size, 6);
        assert_eq!(a.tokens, b.tokens);
        assert!((a.loss - b.loss).abs() < 1e-6);
        for (x, y) in g_acc.iter().zip(&g_ref) {
            assert!((*x - *y).abs() < 1e-5);
        }
        for (x, y) in accumulated
            .collect_params()
            .iter()
            .zip(reference.collect_params())
        {
            assert!((*x - y).abs() < 1e-5);
        }
        assert_eq!(adam_acc.global_step(), 1);
        assert_eq!(adam_ref.global_step(), 1);
    }

    #[test]
    fn released_cpu_buffers_are_rebuilt_and_give_the_same_step() {
        let mut reference = model(101);
        let mut candidate = reference.clone();
        let tokens: Vec<usize> = (0..128).map(|i| (i * 5 + 2) % 7).collect();
        let cfg = TrainConfig { seed: 4242, batch_size: 3, gradient_accumulation_steps: 2, grad_clip_norm: 1.0 };
        let n = reference.collect_params().len();
        let (mut ra, mut ca) = (Adam::new(n, 2e-3), Adam::new(n, 2e-3));
        let (mut rg, mut cg) = (vec![0.0; n], vec![0.0; n]);
        let mut rw = TrainWorkspace::with_threads(&reference, 3);
        let mut cw = TrainWorkspace::with_threads(&candidate, 3);
        cw.release_cpu_buffers();
        assert!(cw.is_empty());
        let a = train_step_reuse(&mut reference, &mut ra, &tokens, cfg, 6, &mut rg, &mut rw).unwrap();
        let b = train_step_reuse(&mut candidate, &mut ca, &tokens, cfg, 6, &mut cg, &mut cw).unwrap();
        assert_eq!(b, a);
        assert_eq!(cg, rg);
        assert_eq!(candidate.collect_params(), reference.collect_params());
        assert!(!cw.is_empty());
    }

    #[test]
    fn reuse_workspace_matches_reference_step_exactly() {
        let mut reference = model(101);
        let mut candidate = reference.clone();
        let tokens: Vec<usize> = (0..128).map(|i| (i * 5 + 2) % 7).collect();
        let cfg = TrainConfig {
            seed: 4242,
            batch_size: 3,
            gradient_accumulation_steps: 2,
            grad_clip_norm: 1.0,
        };
        let n = reference.collect_params().len();
        let mut reference_adam = Adam::new(n, 2e-3);
        let mut candidate_adam = Adam::new(n, 2e-3);
        let mut reference_grads = vec![0.0; n];
        let mut candidate_grads = vec![0.0; n];
        let mut workspace = TrainWorkspace::new(&candidate);

        let a = train_step(
            &mut reference,
            &mut reference_adam,
            &tokens,
            cfg,
            6,
            &mut reference_grads,
        )
        .unwrap();
        let b = train_step_reuse(
            &mut candidate,
            &mut candidate_adam,
            &tokens,
            cfg,
            6,
            &mut candidate_grads,
            &mut workspace,
        )
        .unwrap();

        assert_eq!(b, a);
        assert_eq!(candidate_grads, reference_grads);
        assert_eq!(candidate.collect_params(), reference.collect_params());
        let (_, at, am, av) = reference_adam.export();
        let (_, bt, bm, bv) = candidate_adam.export();
        assert_eq!(bt, at);
        assert_eq!(bm, am);
        assert_eq!(bv, av);
    }

    #[test]
    fn reuse_workspace_stays_exact_across_multiple_steps() {
        let mut reference = model(202);
        let mut candidate = reference.clone();
        let tokens: Vec<usize> = (0..160).map(|i| (i * 3 + 4) % 7).collect();
        let cfg = TrainConfig {
            seed: 991,
            batch_size: 2,
            gradient_accumulation_steps: 2,
            grad_clip_norm: 1.0,
        };
        let n = reference.collect_params().len();
        let mut reference_adam = Adam::new(n, 2e-3);
        let mut candidate_adam = Adam::new(n, 2e-3);
        let mut reference_grads = vec![0.0; n];
        let mut candidate_grads = vec![0.0; n];
        let mut workspace = TrainWorkspace::new(&candidate);

        for step in 0..3 {
            let a = train_step(
                &mut reference,
                &mut reference_adam,
                &tokens,
                cfg,
                step,
                &mut reference_grads,
            )
            .unwrap();
            let b = train_step_reuse(
                &mut candidate,
                &mut candidate_adam,
                &tokens,
                cfg,
                step,
                &mut candidate_grads,
                &mut workspace,
            )
            .unwrap();
            assert_eq!(b, a);
            assert_eq!(candidate_grads, reference_grads);
            assert_eq!(candidate.collect_params(), reference.collect_params());
        }

        let (_, at, am, av) = reference_adam.export();
        let (_, bt, bm, bv) = candidate_adam.export();
        assert_eq!(bt, at);
        assert_eq!(bm, am);
        assert_eq!(bv, av);
    }

    #[test]
    fn zero_accumulation_is_rejected() {
        let bad = TrainConfig {
            gradient_accumulation_steps: 0,
            ..TrainConfig::default()
        };
        assert!(bad.validate().is_err());
    }
}
