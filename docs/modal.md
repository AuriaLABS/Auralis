# Modal: GPUs por segundos

[Modal](https://modal.com) alquila GPUs por segundo, desde una T4 hasta una
H100, sin máquina fija. El plan Starter incluye 30 dólares de crédito al
mes. Lo usamos para medir el motor en GPUs grandes antes de alquilar para C3
y C3b.

## Primera prueba: ¿ve Auralis la GPU?

El motor usa la GPU a través de Vulkan (wgpu). Los contenedores de Modal
traen el controlador de NVIDIA para CUDA, pero puede que no traigan su parte
de Vulkan. Si no la traen, Auralis no puede usar la GPU allí.
`scripts/modal_probe.py` lo comprueba:

```
python -m pip install modal
python -m modal setup                       # una vez: enlaza la cuenta
python -m modal run scripts/modal_probe.py                 # T4, unos céntimos
python -m modal run scripts/modal_probe.py --gpu A100-40GB --bench
```

La imagen compila `auralis-gpu` de `main` en la CPU de Modal, y queda en
caché para las siguientes ejecuciones. Después muestra lo siguiente:

1. `nvidia-smi`;
2. las bibliotecas de Vulkan del controlador;
3. `vulkaninfo`;
4. el adaptador que ve wgpu.

Con `--bench`, mide además el modelo de C2 (`c2-bench`, versión corta) para
compararlo con la 3060.

La última línea resume el resultado:
- `VULKAN_OK: gpu | name=…`: Modal sirve para Auralis.
- `VULKAN_NO: …`: hace falta otro camino, como un backend CUDA u otro
  proveedor con Vulkan.

GPUs disponibles en el script: `T4`, `L4`, `A100-40GB` y `H100`.
