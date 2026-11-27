# Token-level KV-cache eviction with PyTorch

Fourteen Jupyter notebooks teach one main concept at a time and then ask you to implement
it from scratch. Start with 01 and follow the numbered order. Each notebook contains
a concept explanation, a hand-worked example, an executable visualization, a PyTorch warm-up,
an interview-style coding contract, unfinished functions, tests, an integration lab, progressive hints,
failure modes, interview questions, and primary-source reading links.

The core solutions are **yours to write**. No notebook imports a reference solution. You can
run an untouched notebook from top to bottom: teaching cells run, and unfinished exercises
print a clear message. Once implemented, the same cells run the tests and lab against your code.
Failed assertions are not hidden.

## KV-cache basics

A language model first reads the prompt (**prefill**), then generates one token at a time
(**decode**). Each transformer layer saves vectors called **keys** and **values** for each
token in its KV cache. Attention uses a key to work out how much weight to give its token
and uses that token's value to contribute information to the result. Saving these vectors
lets the next step reuse them.

The cache grows as the model sees more tokens. A **budget** limits how many entries it can
keep. **Eviction** removes an entry's key and value from the cache, so later steps can no
longer attend directly to that entry. The original text stays in the conversation.

## Start learning

From this directory, with Python 3.11 or later and a compatible PyTorch build:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install "torch>=2.5" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --prefix .venv --name eviction-course --display-name "Eviction course"
.\.venv\Scripts\python.exe -m jupyterlab
```

Open `notebooks/01_fifo_eviction.ipynb` in JupyterLab. Choose the **Eviction course** kernel
if your notebook opens with a different Python.
On Linux, use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`. On macOS,
use the same path and install directly with `-m pip install -r requirements.txt`.
If PyTorch is already installed in the selected environment, skip the separate PyTorch
install step. For another platform or compute build, use the [PyTorch install selector](https://pytorch.org/get-started/locally/).
After installation, all lessons run offline on a CPU with synthetic tensors. No model weights,
paid API, or GPU is required. Matplotlib displays the examples; the policy code uses PyTorch.

## Notebook map

Difficulty describes the exercise, independently of the concept's priority.
Allow roughly 17–23 hours for the core path, plus review and stretch exercises.

| # | Notebook | Priority | Exercise | Practice |
|---|---|---|---|---|
| 01 | [FIFO eviction](notebooks/01_fifo_eviction.ipynb) | Essential | Easy | Bulk admission, aligned K/V trimming, fixed positive capacity |
| 02 | [Sliding window](notebooks/02_sliding_window.ipynb) | Essential | Medium | Fixed-storage ring, chronology, gapped absolute IDs |
| 03 | [Attention sinks](notebooks/03_attention_sinks.ipynb) | Essential | Medium | Protected IDs, missing sinks, feasibility |
| 04 | [Sink + window](notebooks/04_sink_plus_window.ipynb) | Essential | Medium | Set unions, overlap, strict reservation semantics |
| 05 | [Heavy-hitter eviction](notebooks/05_heavy_hitter_eviction.ipynb) | Essential | Medium | Cumulative/decayed attention, score alignment |
| 06 | [Heavy-hitter + recency](notebooks/06_heavy_hitter_plus_recency.ipynb) | Essential | Medium | Disjoint quotas, exact budget, admission fairness |
| 07 | [Attention-score eviction](notebooks/07_attention_score_eviction.ipynb) | Essential | Medium | Stable softmax, head reduction, value-aware proxy |
| 08 | [Dynamic eviction](notebooks/08_dynamic_eviction.ipynb) | Essential | Hard | Online append/observe/update/gather state machine |
| 09 | [Static eviction](notebooks/09_static_eviction.ipynb) | Important | Medium–Hard | End-of-prefill observations and causal masking |
| 10 | [Head-specific eviction](notebooks/10_head_specific_eviction.ipynb) | Important | Hard | Batched `gather`, independent KV-head maps, GQA implications |
| 11 | [Layer-specific eviction](notebooks/11_layer_specific_eviction.ipynb) | Important | Hard | Ragged budgets, `index_select`, byte accounting |
| 12 | [Periodic eviction](notebooks/12_periodic_eviction.ipynb) | Important | Medium–Hard | Decision scheduling and between-event overflow |
| 13 | [Adaptive cache budgets](notebooks/13_adaptive_cache_budgets.ipynb) | Important | Hard | Constrained marginal allocation and greedy proof |
| 14 | [Learned eviction](notebooks/14_learned_eviction.ipynb) | Advanced | Hard | Logistic training from scratch, leakage, distribution shift |

## How the concepts relate

These are complementary design axes, not fourteen mutually exclusive systems:

| Decision | Examples |
|---|---|
| Which entries deserve slots? | FIFO, recency, sinks, heavy hitters, attention scores, learned scores |
| When do decisions change? | Static selection after prefill, every-step dynamic, periodic |
| Which groups share decisions? | Shared positions, separate KV heads, separate layers |
| How many slots does each group get? | Fixed equal budgets, nonuniform layer budgets, adaptive allocation |

A system might therefore use head-specific, attention-scored static prompt compression,
then dynamic heavy-hitter + recency during decode with adaptive per-head budgets. Every
combination still needs an admission rule, a tie rule, an overflow rule, consistent positions,
and an actual storage layout. Later notebooks state their own contracts rather than silently
inheriting a policy from an earlier lesson.

## Study method and interview readiness

1. Read the concept and explain why KV caches grow during decoding.
2. Predict the worked example and warm-up output shape before running code. Change one input.
3. Read the challenge's parameter table and calling assumptions. State the invariants, then
   implement only the tagged exercise cell.
4. Run tests. Add one adversarial test that targets a likely indexing or budget mistake.
5. Run the lab, change the workload, and explain the memory/quality tradeoff.
6. Discuss complexity, transient memory, and integration with an attention kernel.
7. Reimplement the function in a blank file a day later without hints.

Hints and conceptual interview discussions are collapsed in each notebook. Full optional
solutions are in [solutions/reference.py](solutions/reference.py); avoid opening that file
until you have tried the problem. They favor clarity over GPU efficiency.

After the notebooks, use [CAPSTONE.md](CAPSTONE.md) for a combined mock interview and
evaluation design exercise.

## Scope and important conventions

- Position IDs remain absolute; array offsets change during gathering. K, V, scores, and IDs
  must always refer to the same entries. These IDs are sequence locations, not vocabulary IDs.
  Selection does not implement RoPE or context extension.
- Occupancy is the number of entries already stored. A budget or capacity usually limits
  how many entries a call returns; its scope may be the whole cache, one layer, or one head.
  FIFO uses the positive capacity already set at cache creation.
  An incoming chunk is separate only when the signature says so. The parameter tables
  distinguish counts, caps, reservations, and arguments the caller has already computed.
- Practice choosing between a slice (which can share storage), a clone, `index_select` (one
  index vector), and `gather` (indices can vary by head). For score ties, a stable descending
  `argsort` over chronological input preserves earlier IDs; restore chronology after selection.
- Windows count retained tokens and include the current token where stated. Every challenge
  explicitly defines overlap, zero budgets, ties, and output order.
- Evicted KV cannot reappear unless a separate recomputation/offload mechanism provides it.
- A masked but fully allocated cache has not achieved physical token-storage reduction.
- Returned cache length, scratch/candidate peaks, and allocator memory are different measurements.
- The labs use synthetic attention and features. They verify policy mechanics and expose
  tradeoffs; they do not measure perplexity, generation quality, or actual serving speed.
- Research connections include [StreamingLLM](https://arxiv.org/abs/2309.17453),
  [H₂O](https://arxiv.org/abs/2306.14048), [SnapKV](https://arxiv.org/abs/2404.14469),
  [TOVA](https://arxiv.org/abs/2401.06104), [PyramidKV](https://arxiv.org/abs/2406.02069),
  [Ada-KV](https://arxiv.org/abs/2407.11550), and
  [Learning to Evict from Key-Value Cache](https://arxiv.org/abs/2602.10238).
  Each notebook distinguishes its teaching variant from the cited research method.

## Validation and maintenance

To check the notebooks using actual Jupyter kernels:

```powershell
python scripts/validate_course.py
python scripts/validate_course.py --reference
```

The first command runs the current notebook contents; unfinished exercises skip gracefully.
The second substitutes reference imports **in memory**, then runs every exercise test and
integration lab without overwriting your notebooks. `--quick` runs code/assertions without
Jupyter kernels for faster development. Reports go to `validation_artifacts/`.

The lesson sources live in `scripts/course_*.py` and `scripts/pytorch_drills.py`.
`python scripts/build_notebooks.py` rebuilds
all notebooks and **overwrites notebook edits**; it is for course maintenance, not daily study.
Keep a copy of your solved notebooks before rebuilding. The validator never rebuilds them.
