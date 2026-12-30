"""¿Ve Auralis la GPU en Modal? Prueba de Vulkan y medida rápida (docs/modal.md).

Uso, en una máquina con Python y una cuenta de Modal:
    python -m pip install modal
    python -m modal setup                      # una vez: enlaza la cuenta
    python -m modal run scripts/modal_probe.py                 # T4, unos céntimos
    python -m modal run scripts/modal_probe.py --gpu A100-40GB --bench

GPUs: T4, L4, A100-40GB, H100. AURALIS_REV=<commit> compila otra revisión.

La imagen compila `auralis-gpu` de main en la CPU de Modal, sin
GPU. La función:
1. muestra `nvidia-smi` y busca las bibliotecas de Vulkan del controlador;
2. `vulkaninfo --summary`;
3. `auralis-gpu info`, que dice qué adaptador ve wgpu;
4. con --bench, `auralis-gpu c2-bench` (AURALIS_C2_QUICK=1): pasos por
   segundo del modelo de C2 para compararlo con la 3060.

Si Vulkan no ve la GPU, Auralis no puede usarla aquí: el resultado lo dice y
no gasta más.
"""

import os

import modal

REPO = "https://github.com/AuriaLABS/Auralis.git"
# El ICD de Vulkan del controlador de NVIDIA: Modal monta las bibliotecas del
# controlador del host, pero no siempre su manifiesto.
NVIDIA_ICD = '{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3"}}'


def image(rev: str) -> modal.Image:
    return (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("git", "curl", "build-essential", "pkg-config", "libvulkan1", "vulkan-tools")
        .run_commands(
            "curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable",
            f"git clone {REPO} /auralis && cd /auralis && git checkout {rev}",
            "cd /auralis && /root/.cargo/bin/cargo build --release --features gpu --bin auralis-gpu",
            "mkdir -p /usr/share/vulkan/icd.d",
            f"echo '{NVIDIA_ICD}' > /usr/share/vulkan/icd.d/nvidia_icd.json",
        )
        .env({"NVIDIA_DRIVER_CAPABILITIES": "all", "RUST_BACKTRACE": "1"})
    )


app = modal.App("auralis-probe")
# Revisión del repo que se compila: AURALIS_REV=<commit> para fijar otra.
IMAGE = image(os.environ.get("AURALIS_REV", "main"))


def run(cmd: str, env: dict | None = None) -> tuple[int, str]:
    import os
    import subprocess

    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, env={**os.environ, **(env or {})}, timeout=3600)
    out = (p.stdout + p.stderr).strip()
    print(f"$ {cmd}\n{out}\n(exit {p.returncode})\n", flush=True)
    return p.returncode, out


def probe(bench: bool) -> str:
    run("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv")
    run("ls /usr/lib/x86_64-linux-gnu /usr/lib64 /usr/local/nvidia/lib64 2>/dev/null | grep -iE 'GLX_nvidia|nvidia-glvk|nvidia-gpucomp|nvidia-eglcore' | sort -u")
    run("vulkaninfo --summary 2>&1 | grep -iE 'deviceName|deviceType|driverName|apiVersion|ERROR' | head -20")
    code, out = run("/auralis/target/release/auralis-gpu info")
    if code != 0 or "type=Cpu" in out or "llvmpipe" in out.lower():
        return "VULKAN_NO: wgpu no ve la GPU de NVIDIA en este contenedor"
    verdict = "VULKAN_OK: " + next((l for l in out.splitlines() if l.startswith("gpu |")), out[:200])
    if bench:
        code, out = run("/auralis/target/release/auralis-gpu c2-bench", {"AURALIS_C2_QUICK": "1"})
        verdict += "\n" + "\n".join(l for l in out.splitlines() if l.startswith("c2 |"))[-3000:]
    return verdict


FN = dict(image=IMAGE, timeout=3600)


@app.function(gpu="T4", **FN)
def probe_t4(bench: bool) -> str:
    return probe(bench)


@app.function(gpu="L4", **FN)
def probe_l4(bench: bool) -> str:
    return probe(bench)


@app.function(gpu="A100-40GB", **FN)
def probe_a100(bench: bool) -> str:
    return probe(bench)


@app.function(gpu="H100", **FN)
def probe_h100(bench: bool) -> str:
    return probe(bench)


GPUS = {"T4": probe_t4, "L4": probe_l4, "A100-40GB": probe_a100, "H100": probe_h100}


@app.local_entrypoint()
def main(gpu: str = "T4", bench: bool = False):
    if gpu not in GPUS:
        raise SystemExit(f"--gpu: una de {', '.join(GPUS)}")
    print("\n=== resultado ===\n" + GPUS[gpu].remote(bench))
