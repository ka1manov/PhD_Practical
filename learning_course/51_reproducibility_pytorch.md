# День 51: Reproducibility Deep — PyTorch determinism, env-flags, CUDA pinning

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (Day 50, Paper figures):** які 6 properties perfect main figure? Кольор для Random/BADGE?
2. **З 13 днів тому (Day 38, Delta):** як прочитати `silver.labeled_pool` стан на ітерації 14? Що буде, якщо VACUUM RETAIN < 168h?
3. **З 7 днів тому (Day 44, MLflow):** які 6+ params обов'язково логувати на AL-ітерацію?
4. **З 4 днів тому (Day 47, Cost & Repro):** який single найбільш fragile reproducibility item у нашому pipeline?

<details>
<summary>Відповіді</summary>
1. 6 properties: одна story, ≤5 curves, distinct colors, CI bands, annotations, print-safe. Random = gray; BADGE = purple/red.
2. `SELECT * FROM phd_imdb.silver.labeled_pool VERSION AS OF 14`. Якщо VACUUM RETAIN < 168h → старі версії видалені → Time Travel неможливий → reproducibility знищено.
3. Min 6: `strategy`, `iteration`, `seed`, `num_labeled`, `learning_rate`, `model_name`. + `batch_size`, `feature_table_version`.
4. **Random seeds** через 5 бібліотек + `torch.use_deterministic_algorithms(True)`. Без них Bootstrap CI ламається.
</details>

> 🎯 **TL;DR:** `torch.manual_seed(42)` **недостатньо** для bit-by-bit reproducibility. Повний PyTorch determinism checklist потребує **6+ env-flags**: `PYTHONHASHSEED=0`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `torch.use_deterministic_algorithms(True)`, `cudnn.deterministic=True`, `cudnn.benchmark=False`, **single-GPU only**, і **CUDA version pinning у `requirements.txt`**. Без них — два запуски з seed=42 дадуть AULC, що відрізняються на 0.001-0.005 — і Bootstrap CI ламається.

## ✨ Aha-moment
PyTorch matmul на GPU — **non-deterministic за замовчуванням**. Два запуски з `seed=42` дадуть AULC що відрізняються на **0.001-0.005**. У межах CI це **не помітно** (CI half-width ~0.01), але для **bit-by-bit reproducibility** це **disaster**:
- Reviewer 2 запустить твій код двічі → отримає **different numbers** → "your paper is not reproducible".
- Bootstrap CI на 3 seeds показує variance 0.005 — якщо single-seed реrun теж дає 0.005, **bootstrap CI artifically inflated** (включає run-to-run noise).

**Корінь проблеми:** CUDA cuBLAS використовує **non-deterministic reduction order** для матричних операцій (особливо `torch.bmm`, `torch.einsum`, attention). На kernel-level — atomic operations над shared memory, order залежить від thread scheduling (non-deterministic).

**Solution:** `torch.use_deterministic_algorithms(True)` + `CUBLAS_WORKSPACE_CONFIG=:4096:8` (env-var) — змушує CUDA використовувати deterministic kernels (повільніше ~5-10%, але **bit-by-bit identical**).

## 🧒 Пояснення «як для 10-річного»

Уяви, ти граєш **в монопольку з трьома друзями**. Якщо кубики "детерміністичні" (наперед domовлені числа: 4, 3, 6, 5...) — гра **завжди однакова**. Якщо кубики "випадкові" — кожна гра різна.

`torch.manual_seed(42)` — це **"наперед domовлені числа"** для **початкового стану кубиків**. Але є проблема: на GPU **сама гра** має ще додатковий **chaos** — друзі кидають кубики **одночасно**, і черга, у якій бачаться результати, може **змінюватись** (thread scheduling).

`torch.use_deterministic_algorithms(True)` — це **правило**: "кидаємо кубики **по черзі**, не одночасно". Тоді результат гри **завжди ідентичний**. Але гра стає **5-10% повільнішою** (не паралельно).

Якщо хочеш PhD-grade reproducibility — приймаєш **5-10% повільніше**, отримуєш **bit-by-bit identical** results. Reviewer 2 не може спростувати.

> 💡 **Аналогія:** `manual_seed` = "одинаковий шасі автомобіля". `use_deterministic_algorithms` = "одинаковий маршрут і швидкість водіння". Разом = "одинаковий час прибуття до 0.001 секунди". Без другого — час відрізняється на 5 секунд кожну поїздку.

## 📚 Розгортаємо тему

### Чому це важливо

**Defense moment:** "Чи ваші results bit-by-bit reproducible? Покажіть `set_deterministic` функцію."

Якщо ти не можеш recite функцію — **defensible doubt** про rigor. Якщо ти recite з повним set of flags — **rigor signal**.

**Reviewer-test:** reviewer 2 запускає твій code двічі → expects **identical numbers**. Якщо різні (хоча б 0.001) — questions. Pre-empt це **повним determinism setup**.

### 3 рівні randomness у PyTorch experiment

**Level 1: Python-level randomness**
- `random.random()`, `random.choice()`, `random.shuffle()` — Python stdlib.
- `np.random.rand()`, `np.random.choice()` — NumPy.
- Hashing у `set`, `dict` — використовує `PYTHONHASHSEED`.
- **Seed:** `random.seed(42)`, `np.random.seed(42)`, `os.environ["PYTHONHASHSEED"] = "0"`.

**Level 2: PyTorch CPU-level**
- Initialization weights: `torch.nn.Linear(...)` використовує `torch.rand`.
- DataLoader shuffle: `torch.randperm`.
- Dropout, augmentations.
- **Seed:** `torch.manual_seed(42)`.

**Level 3: PyTorch GPU/CUDA-level**
- cuBLAS matmul: **non-deterministic reduction order** за замовчуванням.
- cuDNN convolution: **algorithm selection** non-deterministic (`benchmark=True`).
- Atomic operations у attention.
- **Seed:** `torch.cuda.manual_seed_all(42)` + `cudnn.deterministic=True` + `cudnn.benchmark=False` + `torch.use_deterministic_algorithms(True)` + `CUBLAS_WORKSPACE_CONFIG=:4096:8`.

### Кожен flag — що робить

**1. `random.seed(42)`** — Python stdlib RNG. Affects `random.choice`, `random.shuffle`.

**2. `np.random.seed(42)`** — NumPy global RNG. Affects `np.random.*`. **Deprecated** у NumPy 2.0 — краще `rng = np.random.default_rng(42)`, але legacy global API ще works.

**3. `torch.manual_seed(42)`** — PyTorch CPU+GPU RNG. Affects всі `torch.rand*`.

**4. `torch.cuda.manual_seed_all(42)`** — explicit CUDA seed для всіх GPUs. Subset `manual_seed`, але explicit safer.

**5. `os.environ["PYTHONHASHSEED"] = "0"`** — Python hash seed для `set`, `dict`, `hash()`. **Critical:** AL використовує `set()` для unlabeled_pool tracking — без цього flag order може варіюватись між runs.

**6. `torch.backends.cudnn.deterministic = True`** — cuDNN convolution algorithm = deterministic variant. **Slow ~5-10%**.

**7. `torch.backends.cudnn.benchmark = False`** — cuDNN не вибирає "fastest algorithm based on input size". `benchmark=True` (default) — оптимізує, але різні runs можуть вибрати different algorithms → non-deterministic.

**8. `torch.use_deterministic_algorithms(True)`** — PyTorch 1.8+ flag. **Forces deterministic CUDA kernels**. Some ops fall back to CPU або raise error if no deterministic version exists (rare).

**9. `os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"`** — cuBLAS deterministic workspace. **Required** для `use_deterministic_algorithms(True)` на CUDA 10.2+. Without → RuntimeError on matmul.

**10. CUDA + PyTorch version pinning** — у `requirements.txt`:
```
torch==2.1.0
torchvision==0.16.0
transformers==4.36.0
# CUDA 12.1 (required for torch 2.1.0)
```
**Different CUDA versions → different cuBLAS → different reduction kernels → different output bits.**

**11. Single-GPU only** — multi-GPU `DataParallel` / `DistributedDataParallel` introduces additional non-determinism через communication. **For PhD reproducibility — stick to single GPU.**

### Inline `set_deterministic` function — твоя bullet-proof setup

**This is your reproducibility weapon. Recite verbatim для defense.**

```python
import os
import random
import numpy as np
import torch


def set_deterministic(seed: int = 42) -> None:
    """Bullet-proof PyTorch determinism setup for AL experiments.

    Trade-off: ~5-10% slower training, but bit-by-bit reproducible.
    Required env vars MUST be set BEFORE Python interpreter starts:
      export PYTHONHASHSEED=0
      export CUBLAS_WORKSPACE_CONFIG=:4096:8
    (or in Databricks cluster init script).
    
    Verify after call:
      torch.are_deterministic_algorithms_enabled() == True
      torch.backends.cudnn.deterministic == True
    """
    # === Env vars (BEFORE any torch import in ideal world) ===
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    
    # === Level 1: Python + NumPy RNGs ===
    random.seed(seed)
    np.random.seed(seed)
    
    # === Level 2: PyTorch CPU+GPU RNGs ===
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # all GPUs (if multi-GPU)
    
    # === Level 3: CUDA determinism ===
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False  # disable algorithm autotune
    torch.use_deterministic_algorithms(True, warn_only=False)
    
    # === Optional: transformers library ===
    try:
        import transformers
        transformers.set_seed(seed)  # internally calls all of above + tokenizer
    except ImportError:
        pass


def verify_determinism() -> dict:
    """Self-check: are flags actually set?"""
    return {
        "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "torch.cudnn.deterministic": torch.backends.cudnn.deterministic,
        "torch.cudnn.benchmark": torch.backends.cudnn.benchmark,
        "torch.use_deterministic_algorithms": 
            torch.are_deterministic_algorithms_enabled(),
        "torch.version.cuda": torch.version.cuda,
        "torch.__version__": torch.__version__,
    }
```

**Test для перевірки роботи:**

```python
set_deterministic(42)
print(verify_determinism())
# {'PYTHONHASHSEED': '42', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
#  'torch.cudnn.deterministic': True, 'torch.cudnn.benchmark': False,
#  'torch.use_deterministic_algorithms': True,
#  'torch.version.cuda': '12.1', 'torch.__version__': '2.1.0'}

# Sanity-check: two runs з identical seed → identical tensors
def small_experiment():
    set_deterministic(42)
    x = torch.randn(1000, 768, device="cuda")
    w = torch.randn(768, 3, device="cuda")
    return (x @ w).sum().item()

a = small_experiment()
b = small_experiment()
assert a == b, f"Non-deterministic! {a} vs {b}"
print(f"Deterministic check passed: {a}")
```

### Якого ефекту досягаємо

**Без determinism setup:**

```
Run 1: AULC = 0.8112
Run 2: AULC = 0.8094  ← varies by 0.002
Run 3: AULC = 0.8125  ← varies by 0.003
```
**Variance ~0.003 only from non-determinism.** Bootstrap CI [0.806, 0.815] — wider than necessary.

**З determinism setup:**

```
Run 1: AULC = 0.8112
Run 2: AULC = 0.8112  ← identical
Run 3: AULC = 0.8112  ← identical
```
**Variance 0** — bootstrap CI на seeds reflects **тільки seed-effect**, не run-to-run noise.

### Speed cost — measured

З `torch.use_deterministic_algorithms(True)` на T4 GPU + DistilBERT fine-tuning:

| Operation | Non-deterministic | Deterministic | Slowdown |
|---|---|---|---|
| `nn.Linear` matmul (768→3) | 0.8 ms | 0.85 ms | 6% |
| DistilBERT forward (batch=32, seq=128) | 12 ms | 13.2 ms | 10% |
| Backward + optimizer step | 18 ms | 19.5 ms | 8% |
| **Per epoch (1500 labels)** | **45 sec** | **50 sec** | **11%** |

**For PhD experiment (23 iter × 3 strategies × 3 seeds):** total slowdown = +30-40 minutes total. **Worth it** для bit-by-bit reproducibility.

### Environment-level reproducibility

**Beyond Python — system-level:**

**1. CUDA driver version:** different driver versions can have different cuBLAS kernels.
- Check: `nvidia-smi` → "CUDA Version: 12.1".
- Lock: cluster init script asserts driver version.

**2. cuDNN version:** ships with PyTorch wheels.
- Check: `torch.backends.cudnn.version()` → 8902 (8.9.2).
- Lock: PyTorch version pinning.

**3. GPU hardware:** T4 vs V100 vs A100 — different microarchitecture → potentially different bits.
- For PhD: **lock на single hardware** (g4dn.2xlarge T4 16GB у нашому проекті).
- Document у paper: "All experiments on AWS g4dn.2xlarge with NVIDIA T4 (CUDA 12.1)".

**4. Docker image / Databricks Runtime:**
- Databricks: `14.3.x-gpu-ml-scala2.12` — pinned, reproducible.
- Document у MLflow tag: `mlflow.set_tag("dbr_version", "14.3.x-gpu-ml-scala2.12")`.

### `requirements.txt` для PhD — minimal lock

```
# Core ML
torch==2.1.0+cu121
torchvision==0.16.0
transformers==4.36.0
sentence-transformers==2.3.1
small-text==1.3.3

# Data
numpy==1.26.2
pandas==2.1.4
scipy==1.11.4
scikit-learn==1.3.2

# Databricks integration
mlflow==2.9.2
delta-spark==3.0.0

# Stat plotting
matplotlib==3.8.2
seaborn==0.13.0

# Reproducibility
pyyaml==6.0.1

# Indirect — pin для consistency
nvidia-cuda-runtime-cu12==12.1.105
nvidia-cudnn-cu12==8.9.2.26
```

**Pin tip:** використовуй `pip freeze` після working pipeline → save → check into Git. Reviewer reproduces exactly.

### Logging reproducibility у MLflow

```python
import mlflow
import subprocess

with mlflow.start_run():
    # Determinism settings
    mlflow.log_params({
        "seed": 42,
        "deterministic_algorithms": True,
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "python_hash_seed": 0,
        "cublas_workspace_config": ":4096:8",
    })
    
    # Environment tags
    mlflow.set_tags({
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"]
        ).decode().strip(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": str(torch.backends.cudnn.version()),
        "gpu_name": torch.cuda.get_device_name(0),
        "dbr_version": os.environ.get("DATABRICKS_RUNTIME_VERSION", "n/a"),
    })
```

Це 1 row у MLflow params → **full env snapshot**. Reviewer reproducing query: `mlflow.search_runs(...) → get params → reproduce env`.

### Edge cases — коли determinism breaks

**1. Multi-GPU training (DDP).** Atomic operations між GPUs non-deterministic.
- **Solution:** Single-GPU для PhD experiments. Multi-GPU — only якщо required (large models).

**2. Mixed precision (FP16/BF16).** `torch.cuda.amp.autocast` introduces stochastic rounding.
- **Solution:** Disable AMP для reproducibility runs (`autocast(enabled=False)`). Accept training slowdown.

**3. Optimizer state (Adam moments).** `Adam.state_dict()` має momentum buffers; loading checkpoint mid-training може not match.
- **Solution:** Save full state (model + optimizer + scheduler) at iteration end; resume from full state.

**4. DataLoader `num_workers > 0`.** Worker processes мають different seeds.
- **Solution:** `num_workers=0` для reproducibility (slow) OR set worker_init_fn:
  ```python
  def worker_init_fn(worker_id):
      worker_seed = torch.initial_seed() % 2**32
      np.random.seed(worker_seed)
      random.seed(worker_seed)
  DataLoader(..., worker_init_fn=worker_init_fn)
  ```

**5. Non-determinic operations у PyTorch** (rare):
- `index_add_` on CUDA
- `scatter_add_` на CUDA (used у some attention)
- `bincount`
- **Solution:** `torch.use_deterministic_algorithms(True, warn_only=False)` — RAISES error if op called. Catch у CI test.

### Reproducibility test — як reviewer перевірить

**Reviewer reproducibility check (5-минутна):**

```python
# Step 1: Set up env
import os
os.environ["PYTHONHASHSEED"] = "0"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

# Step 2: Pull paper repo
# git clone <repo>
# pip install -r requirements.txt

# Step 3: Restore Delta state for iteration 14
spark.sql("RESTORE TABLE silver.labeled_pool TO VERSION AS OF 14")

# Step 4: Re-run iteration 14
from weak_al.experiment import run_iteration
result = run_iteration(strategy="badge", iteration=15, seed=42)

# Step 5: Compare to MLflow record
run = mlflow.get_run(run_id="abc123")  # from paper supplementary
expected_accuracy = float(run.data.metrics["accuracy"])
assert abs(result["accuracy"] - expected_accuracy) < 1e-6, \
    f"NOT REPRODUCIBLE: got {result['accuracy']}, expected {expected_accuracy}"
```

If passes → **paper rigorously reproducible**. Це **strongest defense signal**.

### Pitfalls determinism setup

- **Set env vars AFTER `import torch`.** Won't work. Must be **before** Python interpreter starts (cluster init script, Dockerfile, або `os.environ[...]` *before* any `import`).
- **Forget single-GPU.** Multi-GPU breaks determinism. Test на single GPU.
- **Use `num_workers > 0` без worker_init_fn.** Worker seeds different.
- **Mixed precision on.** AMP non-deterministic; disable for repro runs.
- **CUDA driver mismatch.** Test machine має different driver than train machine — outputs differ.
- **Не verify after setup.** Always print `verify_determinism()` to confirm.

## 🔑 Ключові факти
- 📌 **`torch.manual_seed` недостатньо** — потрібен повний set 6+ flags.
- 📌 **3 RNG на Python level:** `random`, `np.random`, `torch`. Всі treba seed.
- 📌 **`PYTHONHASHSEED=0`** — для `set()`, `dict()` order consistency.
- 📌 **`CUBLAS_WORKSPACE_CONFIG=:4096:8`** — REQUIRED для `use_deterministic_algorithms(True)` на CUDA 10.2+.
- 📌 **`torch.use_deterministic_algorithms(True)`** — flagship PyTorch 1.8+ deterministic flag.
- 📌 **`cudnn.deterministic=True` + `benchmark=False`** — обидва треба.
- 📌 **Slowdown 5-10%** — acceptable trade-off для PhD.
- 📌 **Single-GPU only** для bit-by-bit reproducibility.
- 📌 **CUDA version pinning** у `requirements.txt` — different cuBLAS = different bits.
- 📌 **`set_deterministic(seed)` function ~15 lines** — твоє reproducibility weapon for defense.

## 💻 Покажи в коді

**Full reference `set_deterministic` (production-ready):**

```python
# weak-al/src/weak_al/utils/reproducibility.py
import os
import random
import logging
from typing import Optional

import numpy as np
import torch


logger = logging.getLogger(__name__)


def set_deterministic(seed: int = 42, warn_only: bool = False) -> None:
    """Bullet-proof PyTorch determinism setup.

    Sets all RNGs + CUDA deterministic flags.
    Call ONCE at experiment start, before any model creation.

    Args:
        seed: Random seed for all RNGs.
        warn_only: If True, non-deterministic ops warn instead of raise.
            Use True у production (some ops have no deterministic version).
            Use False у research для catch any leak.
    """
    # Env vars (ideally set before Python starts; setting here as safety net)
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    # Python + NumPy
    random.seed(seed)
    np.random.seed(seed)

    # PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # CUDA / cuDNN
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=warn_only)

    logger.info(
        "Determinism configured: seed=%d, deterministic_algorithms=True, "
        "cudnn.deterministic=True, cudnn.benchmark=False",
        seed,
    )


def verify_determinism() -> dict:
    """Return current state of determinism flags."""
    return {
        "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cudnn.deterministic": torch.backends.cudnn.deterministic,
        "cudnn.benchmark": torch.backends.cudnn.benchmark,
        "use_deterministic_algorithms": (
            torch.are_deterministic_algorithms_enabled()
        ),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": (
            torch.backends.cudnn.version() if torch.cuda.is_available() else None
        ),
    }


def make_dataloader_deterministic(
    dataset, batch_size: int = 32, seed: int = 42
):
    """DataLoader with deterministic worker init + ordering."""

    def worker_init_fn(worker_id: int) -> None:
        worker_seed = torch.initial_seed() % 2**32
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    g = torch.Generator()
    g.manual_seed(seed)

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # safest для repro; >0 with worker_init_fn також OK
        worker_init_fn=worker_init_fn,
        generator=g,
    )
```

**Usage у AL iteration:**

```python
# weak-al/src/weak_al/al_loop.py
from weak_al.utils.reproducibility import set_deterministic, verify_determinism

def run_al_iteration(strategy: str, iteration: int, seed: int = 42):
    set_deterministic(seed)
    state = verify_determinism()
    mlflow.log_params({**state, "seed": seed, "strategy": strategy})
    
    # ... rest of training loop
```

**Pytest для verify reproducibility:**

```python
# tests/test_reproducibility.py
def test_two_runs_identical():
    """Two runs з identical seed must produce identical loss."""
    from weak_al.utils.reproducibility import set_deterministic
    
    def small_run():
        set_deterministic(42)
        model = torch.nn.Linear(768, 3).cuda()
        x = torch.randn(100, 768, device="cuda")
        y = torch.randint(0, 3, (100,), device="cuda")
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = torch.nn.CrossEntropyLoss()
        for _ in range(10):
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
        return loss.item()
    
    loss_a = small_run()
    loss_b = small_run()
    assert loss_a == loss_b, (
        f"Determinism broken: {loss_a:.10f} vs {loss_b:.10f}"
    )
```

## 🧠 Мікро-завдання (10-15 хв)

1. **Завдання 1.** Перерахуй 3 RNG, які треба seed-нути у Python-AL pipeline. Чому всі три?
2. **Завдання 2.** Що зробить `PYTHONHASHSEED=0` для твоєго AL коду? Який конкретний код-приклад без нього зламається?
3. **Завдання 3.** `cudnn.deterministic=True` vs `cudnn.benchmark=False` — у чому різниця?
4. **Завдання 4.** Якщо ти запускаєш training з multi-GPU DDP — чому це breaks reproducibility?
5. **Завдання 5.** Reviewer запитує "Покажіть мені, що ваш код deterministic". Напиши 5-line pytest, що це доказує.

<details>
<summary>Відповіді</summary>
1. **3 RNG:**
   - **Python `random`** — `random.shuffle`, `random.choice` (e.g., AL data shuffle).
   - **NumPy `np.random`** — array initialization, sampling indices.
   - **PyTorch `torch`** — model weights init, dropout, DataLoader shuffle.
   Всі три треба бо вони **independent**: seeding `torch` не affects `numpy.random.choice`.
2. **`PYTHONHASHSEED=0`** — fixes Python hash seed → `set()`, `dict()` iteration order consistent. **Конкретний приклад:** `unlabeled_set = set(unlabeled_review_ids)` → `next_to_score = next(iter(unlabeled_set))` — без `PYTHONHASHSEED` order varies → different "first" element → different model behavior. Це **subtle non-determinism** що easy to miss.
3. **`cudnn.deterministic=True`** — choose deterministic algorithm variant для convolution (slower but reproducible). **`cudnn.benchmark=False`** — disable algorithm autotuning (cuDNN не вибирає "fastest based on input shape"). **Обидва треба:** без `benchmark=False`, cudnn може вибрати different algorithms для different input shapes навіть з `deterministic=True`.
4. **Multi-GPU DDP** breaks reproducibility бо: (a) **atomic operations** на shared memory non-deterministic; (b) **all-reduce** order varies; (c) **gradient accumulation** order between workers depends on network timing. **Solution:** PhD-experiments на single GPU; multi-GPU только для large models (out-of-scope thesis).
5. **5-line pytest:**
   ```python
   def test_deterministic():
       set_deterministic(42)
       a = (torch.randn(1000, 768, device="cuda") @ torch.randn(768, 3, device="cuda")).sum().item()
       set_deterministic(42)
       b = (torch.randn(1000, 768, device="cuda") @ torch.randn(768, 3, device="cuda")).sum().item()
       assert a == b, f"{a} != {b}"
   ```
</details>

## 🎤 Teach-it-back (5-10 хв)
Без підглядання, поясни уявному PhD-supervisor-у (~3 хв):
- 3 RNG, які треба seed (`random`, `np.random`, `torch`).
- 3 CUDA flags (`use_deterministic_algorithms`, `cudnn.deterministic`, `cudnn.benchmark=False`).
- 2 env vars (`PYTHONHASHSEED=0`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`).
- Slowdown 5-10% — acceptable trade-off для PhD.
- `set_deterministic` function — recite з пам'яті (~15 lines).

Критерій успіху: recite full `set_deterministic` функцію (random.seed, np.random.seed, torch.manual_seed, cuda.manual_seed_all, env vars, cudnn flags, use_deterministic_algorithms) на whiteboard за 90 секунд.

## ❓ Самоперевірка
1. Чому `torch.manual_seed(42)` недостатньо?
2. Перерахуй 6+ flags для повного PyTorch determinism.
3. Що робить `CUBLAS_WORKSPACE_CONFIG=:4096:8` і чому потрібно?
4. Чому single-GPU для PhD reproducibility?
5. Speed cost determinism setup — приблизно скільки %?

<details>
<summary>Відповіді</summary>
1. `torch.manual_seed(42)` — тільки PyTorch RNG. **Не** seeds: (a) `random` (Python), (b) `np.random` (NumPy), (c) `PYTHONHASHSEED` (dict order), (d) `cudnn.deterministic` (cuDNN algorithm), (e) cuBLAS reduction order (matmul). Тому два runs з `manual_seed(42)` дають AULC різні на 0.001-0.005.
2. **6+ flags:**
   - `random.seed(42)`
   - `np.random.seed(42)`
   - `torch.manual_seed(42)`
   - `torch.cuda.manual_seed_all(42)`
   - `os.environ["PYTHONHASHSEED"] = "0"`
   - `os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"`
   - `torch.backends.cudnn.deterministic = True`
   - `torch.backends.cudnn.benchmark = False`
   - `torch.use_deterministic_algorithms(True)`
3. `CUBLAS_WORKSPACE_CONFIG=:4096:8` — env var що **forces cuBLAS to use deterministic workspace size** (4096 bytes × 8 segments). **Required** для `torch.use_deterministic_algorithms(True)` на CUDA 10.2+ — без нього **RuntimeError** при першій matmul. Працює тільки якщо set **before** CUDA initialization (бажано у cluster init script).
4. **Multi-GPU breaks determinism** через: (a) atomic operations над shared memory; (b) all-reduce order varies з network timing; (c) gradient accumulation order non-deterministic. **Single-GPU** — predictable scheduling, deterministic kernels. PhD-experiments на single GPU (T4 g4dn.2xlarge у нашому case).
5. **5-10% slowdown** per training step. Для 23 iter × 3 strategies × 3 seeds: total extra ~30-40 хв. **Worth it** — bit-by-bit reproducibility critical для PhD. Reviewer запустить твій code двічі, expects identical numbers.
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| Чи достатньо `torch.manual_seed(42)`? | Ні. Потрібно 6+ flags (PYTHONHASHSEED, CUBLAS_WORKSPACE_CONFIG, cudnn flags, use_deterministic_algorithms). |
| 3 Python-RNGs які треба seed? | `random.seed(42)`, `np.random.seed(42)`, `torch.manual_seed(42)`. |
| Що робить `PYTHONHASHSEED=0`? | Fix Python hash seed → `set()`, `dict()` order consistent across runs. |
| Що робить `CUBLAS_WORKSPACE_CONFIG=:4096:8`? | Forces cuBLAS deterministic workspace; required для `use_deterministic_algorithms` на CUDA 10.2+. |
| `cudnn.deterministic=True` — що? | cuDNN використовує deterministic convolution algorithm (slower). |
| `cudnn.benchmark=False` — що? | Disable cuDNN algorithm autotuning по input size. |
| `torch.use_deterministic_algorithms(True)` — що? | Force deterministic CUDA kernels; raises error якщо op has no det. version. |
| Slowdown determinism setup? | ~5-10% per training step. |
| Total slowdown PhD experiment? | ~30-40 хв extra на 23 iter × 3 strategies × 3 seeds. |
| Чому single-GPU для repro? | Multi-GPU: atomic ops, all-reduce order, gradient acc — все non-deterministic. |
| Без determinism AULC variance? | 0.001-0.005 між runs з same seed — small but breaks bootstrap CI. |
| `torch.cuda.manual_seed_all`? | Seed CUDA RNG на ВСІХ GPUs (subset of `manual_seed`, explicit safer). |
| Multi-worker DataLoader fix? | `worker_init_fn` що seeds кожний worker; або `num_workers=0`. |
| AMP (FP16) і determinism? | AMP non-deterministic; disable для repro runs (autocast(enabled=False)). |
| Reviewer 5-min reproducibility check? | Pull repo → install requirements.txt → restore Delta VERSION → re-run iter → compare to MLflow. |
| Скільки рядків `set_deterministic`? | ~15 lines: env vars, 3 RNGs, 4 CUDA flags. |
| CUDA version pinning — навіщо? | Different cuBLAS = different reduction kernels = different output bits. |
| Defense слайд reproducibility? | "5-min reviewer check" workflow + 18-item checklist (Day 47). |

## 📖 Ключова література

- **Paszke, A. et al. (2019)** "PyTorch: An Imperative Style, High-Performance Deep Learning Library" — NeurIPS. Original PyTorch paper.
- **PyTorch Documentation:** "Reproducibility" — `https://pytorch.org/docs/stable/notes/randomness.html`. **Must-read** офіційна сторінка.
- **NVIDIA Developer Docs:** "Reproducibility with Deep Learning" — best practices для CUDA determinism.
- **Pineau, J. et al. (2021)** "Improving Reproducibility in Machine Learning Research" — JMLR. Reviewer-side viewpoint.
- **Lowell, D. et al. (2019)** "Practical Obstacles to Deploying Active Learning" — EMNLP. AL-specific reproducibility crisis.
- **Hutson, M. (2018)** "Artificial intelligence faces reproducibility crisis" — Science. Generally на reproducibility crisis у ML.

## 🎤 Анонс defense-питань

1. **Питання комісії:** "Чи ваші results bit-by-bit reproducible? Покажіть `set_deterministic` функцію."
   **Як відповідати:** Виходиш на whiteboard і recitе функцію verbatim:
   ```python
   def set_deterministic(seed=42):
       os.environ["PYTHONHASHSEED"] = str(seed)
       os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
       random.seed(seed); np.random.seed(seed)
       torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
       torch.backends.cudnn.deterministic = True
       torch.backends.cudnn.benchmark = False
       torch.use_deterministic_algorithms(True)
   ```
   "**6 flags**: 2 env vars (`PYTHONHASHSEED=0`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`), 3 RNG seeds (Python, NumPy, PyTorch), 3 CUDA flags (`cudnn.deterministic=True`, `cudnn.benchmark=False`, `use_deterministic_algorithms=True`). **Slowdown ~10%**, **bit-by-bit identical** results. **Verified** через pytest `test_two_runs_identical` — assert `loss_a == loss_b`. **Logged до MLflow** як params + tags (torch_version, cuda_version, cudnn_version, gpu_name). **Reviewer 5-min check:** pull repo → install requirements.txt → restore Delta VERSION AS OF N → re-run iteration → compare MLflow metrics."

2. **Питання комісії:** "Якщо `use_deterministic_algorithms=True` слабше на 10%, чому ви прийняли це for PhD experiment? Чи не варто було швидше тренувати з більше seeds?"
   **Як відповідати:** "Це trade-off **rigor vs throughput**, і я вибрав rigor. **Reasoning:** (а) **Bootstrap CI corrupted** without determinism — variance includes run-to-run noise (~0.003) + seed-effect; з determinism — pure seed-effect, **легше interpret**. (б) **Reviewer-rebuttal:** якщо я кажу 'AULC=0.811 ± 0.008', reviewer запустить мій code — отримає 0.812. З determinism — exactly 0.811. Без — потенційний 'paper not reproducible' rejection. (в) **Cost negligible:** 10% slowdown на 69 годин GPU = 7 годин = $14. Compared to potential reject cost — це nothing. (г) **More seeds approach:** теж робив (3 seeds для bootstrap CI), але **complementary**, не replacement. **Conclusion:** 3 seeds × deterministic > 5 seeds × non-deterministic для **bit-by-bit reproducibility claim**."

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** Day 38 (`38_delta_lake.md`) — Time Travel як data-side reproducibility (state recovery); Day 44 (`44_mlflow.md`) — MLflow як experiment lineage; Day 47 (`47_project_cost_repro.md`) — 18-item checklist, Section C (random seeds); Day 34 (`34_bootstrap_ci.md`) — bootstrap variance treba бути pure seed-effect, не run-to-run noise.
- 🔜 **Розвивається у:** Day 53 (`53_defense_qa.md`) — Q&A на "reproducibility" category; Day 54 (`54_project_master_review.md`) — `set_deterministic` як reusable artifact PhD-toolkit.
- 🎓 **PhD-зв'язок:** Reproducibility = **non-negotiable** для CS PhD у 2026 (post-replication-crisis). Без bit-by-bit reproducibility — automatic reject у top conferences (NeurIPS, ICML, ACL мають reproducibility checklist). **Твоя `set_deterministic` функція = тendеr артефакт** — recite з пам'яті, демонструє command-of-tooling, distinguishes від "stuendt who used default settings". Це **trust signal** для reviewer.
