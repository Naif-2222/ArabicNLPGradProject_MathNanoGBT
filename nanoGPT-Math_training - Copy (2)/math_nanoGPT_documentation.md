# Math nanoGPT — Technical Documentation

A character-level GPT trained from scratch on synthetic arithmetic. Project structure follows Karpathy's nanoGPT, so `model.py`, `train.py`, and `configurator.py` are upstream (unmodified except in trivial ways). The files documented here are the **project-specific** code: data generation, training configs, evaluation, sampling, plotting, and the Streamlit demo.

**Pipeline overview**

1. `data/arithmetic/prepare.py` generates a billion synthetic arithmetic problems and tokenizes them into `train.bin` / `val.bin` plus a `meta.pkl` vocabulary file.
2. A config file like `config/path_a_huge.py` is consumed by Karpathy's `train.py` to produce a checkpoint in `out-path-a-*/ckpt.pt`.
3. `eval/arithmetic_eval.py` runs exact-match accuracy on held-out random problems, with per-operator and per-chain-length breakdown.
4. `sample_arithmetic.py` is an interactive REPL.
5. `plot_loss.py` parses training logs and produces loss curves.
6. `app.py` is the Streamlit demo that ties everything together for the defense.

The cross-file contract is **`meta.pkl`**: it carries the tokenizer (`stoi`, `itos`), the `reverse_answer` flag, and the generation regime (`all_ops`, `max_operand`, `max_shift`, `max_exp`). Every downstream script reads it. If you change the data generator you re-generate `meta.pkl`, and every consumer adapts automatically.

---

## 1. `data/arithmetic/prepare.py`

### Purpose

Generates a synthetic arithmetic dataset of N samples (default 1 billion), writes it as text to `input.txt`, then stream-encodes it into `train.bin` and `val.bin` using a fixed character vocabulary. Saves `meta.pkl` for the tokenizer.

### How to run

```
python data/arithmetic/prepare.py
```

Run from project root. Total wall-clock: ~30–60 minutes at 1B samples on a modern desktop. Disk footprint after encoding: ~25 GB total (`input.txt` ~12 GB, `train.bin` ~24 GB, `val.bin` ~240 MB). `input.txt` is safe to delete after encoding.

### Output files (in `data/arithmetic/`)

- `input.txt` — raw text, one expression per line, format `expr=answer\n`.
- `train.bin` — `uint16` token IDs for the first `TRAIN_FRAC` of `input.txt`.
- `val.bin` — `uint16` token IDs for the remainder.
- `meta.pkl` — pickle dict with vocab and generation flags. The contract with the rest of the project.

### Module-level constants

| Name | Default | Meaning |
|---|---|---|
| `NUM_SAMPLES` | `1_000_000_000` | Total problems to generate. Lower (e.g. 200M) for ~10-minute test runs. |
| `TRAIN_FRAC` | `0.99` | Fraction of bytes that go to `train.bin`; rest goes to `val.bin`. Skewed because the dataset is huge — even 1% is 10M val samples. |
| `SEED` | `42` | Python `random` seed for reproducibility. Set globally with `random.seed(SEED)` at module load. |
| `ARITH_OPS_FOR_CHAIN` | `['+','-','*']` | Operators allowed inside multi-operator chain expressions. Power, bitwise, and shift are not chained because chained semantics aren't well-defined in the model's input language. |
| `ALL_OPS` | `['+','-','*','/','%','**','|','&','>>','<<']` | All operators that can appear in single-operator expressions. |
| `MAX_OPERAND` | `99` | Operands stay in `[0, MAX_OPERAND]`. Picked so even the largest plausible result keeps the output reasonably bounded. |
| `MAX_SHIFT` | `16` | Cap on the right-hand side of `<<` and `>>`. `99 << 16` = 6,488,064 (7 digits). |
| `MAX_EXP` | `4` | Cap on the right-hand side of `**`. `99 ** 4` = 96,059,601 (8 digits). |
| `P_SINGLE` | `0.6` | Probability a generated expression is single-operator. |
| `P_3_OPS` | `0.1` | Probability of a 3-operator chain. The remaining 30% are 2-operator chains. |
| `REVERSE_ANSWER` | `True` | If True, the answer is written with digits reversed (least-significant first), so the model predicts digits in the natural carry direction of arithmetic. The key trick from Lee et al., *Teaching Arithmetic to Small Transformers*, 2023. |

### Functions

#### `compute_single(a, op, b) → int`
Pure dispatch: returns the result of applying `op` to `a, b`. Uses **integer** division (`//`) for `/` so all answers are integers — this is critical because the vocab has no decimal point. Raises `ValueError` if `op` is unrecognized. The dispatch is a straight if-ladder over all 10 operators in `ALL_OPS`.

#### `compute_chain(operands, operators) → int`
Evaluates a chain like `a + b * c - d` with standard precedence (multiplication binds tighter than `+`/`-`). Two-pass implementation:

1. Walk left to right collecting `nums` and `rem` (the operators that survive precedence reduction). Each `*` is fused into the last `nums` entry immediately; `+` and `-` get pushed onto `rem` and start a new term.
2. Apply the remaining `rem` operators (only `+` / `-`) left to right.

Returns the integer result. Only handles `+`, `-`, `*` — chains never include other operators (precondition from `random_expression`).

#### `format_answer(result) → str`
Stringifies the answer. If `REVERSE_ANSWER=True`, reverses the digit order, keeping a leading minus sign attached: `123 → "321"`, `-45 → "-54"`, `0 → "0"`.

#### `random_expression() → str`
Generates one random expression and returns the line `"expr=answer"`.

Branching on a single `r = random.random()`:

- `r < P_SINGLE` (60%): single-operator expression. Operand `a` is uniform on `[0, MAX_OPERAND]`. Operand `b` is operator-dependent:
  - `/`, `%`: `b ∈ [1, MAX_OPERAND]` (no zero divisor).
  - `**`: `b ∈ [0, MAX_EXP]`.
  - `<<`, `>>`: `b ∈ [0, MAX_SHIFT]`.
  - All others: `b ∈ [0, MAX_OPERAND]`.
- `P_SINGLE ≤ r < P_SINGLE + P_3_OPS` (10%): 3-operator chain.
- Else (30%): 2-operator chain.

For chains, all operands are uniform on `[0, MAX_OPERAND]` and operators are uniform on `ARITH_OPS_FOR_CHAIN`.

#### `main()`
The two-stage pipeline.

**Stage 1 — Stream text generation**:

- Open `input.txt` with an 8 MB write buffer (`buffering=8*1024*1024`) — much faster than the default 4 KB buffer at this scale.
- Loop `NUM_SAMPLES` times: generate expression, write line, increment counter.
- Every 10M samples, print elapsed minutes, throughput (M samples/s), and ETA.

**Vocab construction**:

- The character set is hard-coded as `set('0123456789+-*/%&|<>=\n')` — 17 chars. The multi-char operators `**`, `<<`, `>>` decompose into single chars already in the set, so they need no special treatment.
- `stoi` and `itos` are dict maps from sorted characters.
- `lookup` is a NumPy `uint16` array of length 256 indexed by ASCII byte value, giving the token ID. This is the trick that makes stage 2 fast: an entire 64 MB chunk gets encoded with a single fancy-indexing op.

**Stage 2 — Vectorized encoding**:

- Iterate `input.txt` in 64 MB chunks.
- For each chunk: read bytes → `np.frombuffer(chunk, dtype=np.uint8)` → `lookup[arr]` → `uint16` token IDs.
- Write to `train.bin` if `chunk_end <= train_bytes`, to `val.bin` if `bytes_done >= train_bytes`, or split the chunk if it straddles the boundary.
- `train_bytes = int(TRAIN_FRAC * file_size)` is computed once. The split is **byte-aligned**, not sample-aligned, but each ASCII byte is one token, so there's no token misalignment — at worst one problem straddles the train/val boundary.

**`meta.pkl` schema**:

```python
{
    "vocab_size":     int,         # 17
    "itos":           {int: str},  # id -> char
    "stoi":           {str: int},  # char -> id
    "reverse_answer": bool,        # REVERSE_ANSWER
    "max_operand":    int,         # MAX_OPERAND
    "max_shift":      int,         # MAX_SHIFT
    "max_exp":        int,         # MAX_EXP
    "all_ops":        [str],       # ALL_OPS
}
```

Every downstream script reads this to know the tokenizer and the data regime.

### Cross-file connections

- `meta.pkl` is the **contract** between `prepare.py` and all of `eval/arithmetic_eval.py`, `sample_arithmetic.py`, and `app.py`. Adding a new operator to `ALL_OPS` means regenerating data, retraining, and (for consumers that pattern-match operator strings) updating eval/app too.
- `train.bin` and `val.bin` are consumed by upstream Karpathy `train.py` via `np.memmap(..., dtype=np.uint16)`. The `uint16` choice is what limits the vocab to 65,536 tokens — comfortably more than 17.

### Watch-outs

- **Adding a multi-char operator with new characters** (e.g. `^`) requires updating the hard-coded vocab string, regenerating, **and** retraining.
- **The train/val split is byte-aligned**, so a single problem can straddle the boundary. Negligible.
- **Resuming a partial generation isn't supported** — an interrupted run requires deleting `input.txt` and starting over.
- **The seed only fixes Python `random`** — NumPy randomness is not used by the generator, so re-running with the same `SEED` does give identical data.
- **The vocab assumes ASCII**, which is fine — every char in the set fits in one byte.

---

## 2. `config/path_a_huge.py`

### Purpose

The flagship training config: GPT-2 small architecture (~85M params) on the full arithmetic dataset, ~10 hours on RTX 4080 Laptop. This file is **not executed directly** — it's loaded by Karpathy's `configurator.py`, which `exec`s it inside `train.py`'s namespace so the assignments here override the defaults declared at the top of `train.py`.

### How to run

```
python train.py config/path_a_huge.py
```

### Settings, grouped

#### I/O

| Var | Value | Meaning |
|---|---|---|
| `out_dir` | `'out-path-a-huge'` | Checkpoint directory. `ckpt.pt` lands here. |
| `eval_interval` | `1000` | Run validation every N iters. |
| `eval_iters` | `200` | How many batches to average val loss over. |
| `log_interval` | `100` | Console logging cadence. |
| `always_save_checkpoint` | `True` | Overwrite `ckpt.pt` every eval regardless of val-loss improvement. Crash-safety setting for long overnight runs. |

#### Weights & Biases

| Var | Value | Meaning |
|---|---|---|
| `wandb_log` | `False` | Disabled — no remote logging. |
| `wandb_project` | `'math-gpt'` | Project name if you enable it later. |
| `wandb_run_name` | `'path-a-huge'` | Run name if you enable it later. |

#### Data

| Var | Value | Meaning |
|---|---|---|
| `dataset` | `'arithmetic'` | Folder under `data/` that holds `train.bin`, `val.bin`, `meta.pkl`. |
| `gradient_accumulation_steps` | `2` | Effective batch size = `batch_size * gradient_accumulation_steps * world_size` = `32 * 2 * 1` = 64. |
| `batch_size` | `32` | Per-step micro-batch. |
| `block_size` | `256` | Context length. Comfortably longer than any expression (longest is ~20 chars for 3-op chains with 8-digit results). |

#### Model — GPT-2 small (~85M params)

| Var | Value | Meaning |
|---|---|---|
| `n_layer` | `12` | Transformer blocks. |
| `n_head` | `12` | Attention heads. Head dim = `n_embd / n_head` = 64. |
| `n_embd` | `768` | Hidden size. Matches GPT-2 small exactly. |
| `dropout` | `0.0` | No dropout — synthetic infinite-data regime, no overfitting risk. |
| `bias` | `False` | No bias in Linears or LayerNorms. Slightly faster and reportedly slightly better. |

#### Optimizer

| Var | Value | Meaning |
|---|---|---|
| `learning_rate` | `3e-4` | Peak LR. Conservative for the model size — bigger models tolerate less LR. |
| `max_iters` | `200000` | Stop after this many iters. Targeted for ~10-hour wall-clock. (Actual run stopped earlier at ~119k per the ablation table.) |
| `weight_decay` | `1e-1` | Applied only to 2-D parameters in `configure_optimizers`. |
| `beta1` | `0.9` | AdamW β₁. |
| `beta2` | `0.95` | AdamW β₂. GPT-2-style (lower than the PyTorch default 0.999 to handle the noisier loss surface of LMs). |
| `grad_clip` | `1.0` | Global L2 grad-norm clip. |

#### LR schedule

| Var | Value | Meaning |
|---|---|---|
| `decay_lr` | `True` | Enable cosine schedule. |
| `warmup_iters` | `1000` | Linear ramp from 0 → `learning_rate` over the first 1k iters. |
| `lr_decay_iters` | `200000` | Cosine decays from peak down to `min_lr` over this many iters. Matches `max_iters`. |
| `min_lr` | `3e-5` | Floor LR (10% of peak). |

#### System

| Var | Value | Meaning |
|---|---|---|
| `device` | `'cuda'` | Self-explanatory. |
| `dtype` | `'bfloat16'` | Mixed precision. RTX 4080 supports bf16 natively. |
| `compile` | `False` | `torch.compile` disabled — known instability on Windows + PyTorch versions through 2.x. |

### Cross-file connections

`configurator.py` reads this file as a Python script and `exec`s it. Names that match `train.py`'s top-level defaults get overridden. New names you add here just become extra globals — `train.py` won't see them unless you also reference them up there.

### Watch-outs

- The `out_dir` must not collide with previous runs unless `always_save_checkpoint=True` and you intend to overwrite.
- `compile=False` on Windows is a hard constraint — `torch.compile` triggers Triton paths that don't fully work on Windows. Leave it off.
- Effective batch size depends on **all three** of `batch_size`, `gradient_accumulation_steps`, and the DDP world size. Single-GPU here means world size = 1.

---

## 3. `config/path_a_small_reversed.py`

### Purpose

An ablation config — identical architecture and iter count to `path_a_small.py` (the baseline) but with the data generator's `REVERSE_ANSWER=True`. Isolates the effect of the **reversal trick** from the effect of **scale + steps**. Together with `path_a_small.py` and `path_a_medium.py`, this gives a clean 3-row ablation for the project defense.

### How to run

```
python train.py config/path_a_small_reversed.py
```

This assumes `data/arithmetic/` was generated with `REVERSE_ANSWER=True`. There's no per-config control of the data — the data and the config must agree on the regime, and `meta.pkl` is what records which regime the data is in.

### Settings (deltas from `path_a_huge.py`)

The structure mirrors `path_a_huge.py` exactly, so only the differences matter:

| Var | Value | Note |
|---|---|---|
| `out_dir` | `'out-path-a-small-reversed'` | Distinct from the baseline so checkpoints don't collide. |
| `eval_interval` | `250` | More frequent — short run. |
| `eval_iters` | `100` | Lighter eval. |
| `log_interval` | `50` | More frequent logging. |
| `always_save_checkpoint` | `False` | Save only on val-loss improvement — fine for short runs. |
| `wandb_run_name` | `'path-a-small-reversed'` | — |
| `batch_size` | `64` | Larger micro-batch since the model is tiny and fits easily. |
| `block_size` | `128` | Halved — small models, shorter context. |
| `n_layer` | `4` | — |
| `n_head` | `4` | Head dim = 128 / 4 = 32. |
| `n_embd` | `128` | Total ~0.79M params. |
| `learning_rate` | `1e-3` | Higher LR for the smaller model. |
| `max_iters` | `5000` | Quick ablation. |
| `beta2` | `0.99` | Slightly higher than the flagship's 0.95 — tiny models tolerate it. |
| `warmup_iters` | `100` | Proportional to run length. |
| `lr_decay_iters` | `5000` | Decays over the full run. |
| `min_lr` | `1e-4` | 10% of peak. |

Settings not listed are identical to `path_a_huge.py` (`dataset`, `gradient_accumulation_steps=1`, `dropout=0.0`, `bias=False`, `weight_decay=1e-1`, `beta1=0.9`, `grad_clip=1.0`, `decay_lr=True`, `device='cuda'`, `dtype='bfloat16'`, `compile=False`).

### Cross-file connections

Same as `path_a_huge.py`. The companion configs `path_a_small.py` (baseline, `REVERSE_ANSWER=False`) and `path_a_medium.py` (mid-scale, reversed) make the ablation row set.

### Watch-outs

- **Data must match the config**: the `meta.pkl` must have `reverse_answer=True` for this run to be testing what it claims to test. If you regenerate data with the flag flipped, this config silently trains a model on the wrong regime.

---

## 4. `eval/arithmetic_eval.py`

### Purpose

Computes exact-match accuracy on a fresh batch of held-out random problems, broken down per-operator and per-chain-length. Auto-detects the data regime from `meta.pkl`, so a single binary works for all three Path A configs.

### How to run

```
python eval/arithmetic_eval.py --out_dir out-path-a-huge --num_problems 1000
```

Output is printed to stdout — for the flagship run, this is what gets captured into `results/path_a_huge_eval.txt`.

### Imports of note

```python
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from model import GPTConfig, GPT
```

The two-level `dirname` walks `eval/arithmetic_eval.py → eval/ → project root`. The `sys.path` injection is what lets `from model import ...` work despite the script living in a subdirectory.

### CLI arguments

| Arg | Default | Meaning |
|---|---|---|
| `--out_dir` | `'out-path-a-huge'` | Where `ckpt.pt` lives. |
| `--num_problems` | `1000` | How many random held-out problems to grade. |
| `--max_new_tokens` | `20` | Generation length budget per problem. ~10 chars covers any answer with margin. |
| `--temperature` | `0.1` | Near-greedy. The model is being evaluated, not sampled diversely. |
| `--seed` | `1337` | Seeds both `random` and `torch`. Reproducible eval. |
| `--device` | `'cuda'` | — |

### Functions

#### `compute_single(a, op, b)` and `compute_chain(operands, operators)`
**Verbatim copies** of the same functions in `data/arithmetic/prepare.py`. Reproducing them here rather than importing keeps `eval/` independent of `data/arithmetic/`'s Python module path. Functionally identical — if you change one you must change the other.

#### `random_expression(all_ops, max_operand, max_shift, max_exp, p_single=0.6, p_3_ops=0.1) → (expr, result, kind)`
Mirror of the generator in `data/arithmetic/prepare.py`, with two differences:

1. Parameters that were module constants in `prepare.py` are now function arguments — passed in from `meta.pkl` so the eval matches the data regime even if you change the generator later.
2. Returns a third value `kind` — a label like `'+'` (the operator, for single-op samples) or `'chain-2'` / `'chain-3'` (for chains). This is the bucket key for the per-operator and per-chain-length breakdown.

`arith_ops` is recomputed as the intersection of `['+', '-', '*']` with `all_ops`. (In practice `all_ops` always includes these three.)

#### `parse_answer(s, reversed_) → int | None`
Strips whitespace, optionally un-reverses (keeping the leading minus attached), and `int()`-converts. Returns `None` if the string can't be parsed — i.e. the model emitted garbage. Counts as wrong in the accuracy tally.

#### `load_model(out_dir, device) → GPT`
Standard checkpoint loader:

1. `torch.load(ckpt_path, map_location=device, weights_only=False)` — note `weights_only=False`. The newer PyTorch default is `True`, which would reject the `model_args` dict in the checkpoint.
2. Build `GPT(GPTConfig(**ckpt['model_args']))`.
3. **Strip `_orig_mod.` prefix** from state dict keys. This prefix is what `torch.compile` adds. Stripping it lets a compiled checkpoint load cleanly into a non-compiled model.
4. `model.load_state_dict(state)`, then `.to(device).eval()`.

#### `main()`
1. Parse CLI args; seed both `random` and `torch`.
2. `load_model(args.out_dir, args.device)`.
3. Load `meta.pkl`. Extract `stoi`, `itos`, `reversed_`, `all_ops`, `max_operand`, `max_shift`, `max_exp` with sensible defaults (so old `meta.pkl` files without the new keys still work).
4. Build local `encode` and `decode` closures.
5. Print the data regime for verification.
6. Initialize counters: `correct = 0`, `by_kind = defaultdict(lambda: [0, 0])` — each entry is `[correct, total]`.
7. Loop `num_problems` times: generate a random `(expr, true_result, kind)`, build prompt `expr + '='`, encode, `model.generate(temperature=0.1)`, decode the completion, cut at the first newline, parse, compare, update counters.
8. For the first 12 problems, print one line each with `OK`/`XX`, the prompt, the raw completion, the parsed prediction, and the true answer. Sanity check that the eval is wired correctly.
9. Print final results: overall accuracy, per-operator table in canonical operator order (`+ - * / % ** | & >> <<`), per-chain-length table.

### Cross-file connections

- Reads `data/arithmetic/meta.pkl` directly via relative path. Hard-coded — the eval assumes you run from project root.
- Reads `ckpt.pt` from `--out_dir`.
- Imports `GPT`, `GPTConfig` from project-root `model.py`.

### Watch-outs

- **`weights_only=False` is required** for current Karpathy checkpoint format. If you upgrade PyTorch and `torch.load` starts complaining, this is the flag.
- **Eval randomness is reproducible** via `--seed`, but only at the same `--num_problems`. Comparing N=1000 vs N=5000 evals at the same seed will not see the first 1000 problems repeated — the seed sets the stream, and a longer run consumes more of it.
- **The `compute_single` / `compute_chain` duplication** is a code-smell but intentional — keeps `eval/` decoupled from `data/`. If you refactor either, update both.

---

## 5. `sample_arithmetic.py`

### Purpose

Interactive REPL for the math GPT. Type an expression at the prompt, see the model's answer next to the true answer. Useful for spot-checking, demo dry-runs, and debugging tokenization issues.

### How to run

```
python sample_arithmetic.py --out_dir out-path-a-huge
```

At the prompt:

```
> 12+34=
> 99*99=
> 50<<5=
> 100%7=
> q
```

### CLI arguments

| Arg | Default | Meaning |
|---|---|---|
| `--out_dir` | `'out-path-a-huge'` | Checkpoint directory. |
| `--max_new_tokens` | `20` | Generation budget. |
| `--temperature` | `0.1` | Near-greedy. |
| `--device` | `'cuda'` | — |

### Functions

#### `parse_answer(s, reversed_) → (int | None, str)`
Same as the eval-side version but **returns two values**: the parsed integer (or `None`) and the un-reversed string (so the REPL can show the user what reversal was undone). Used for the "raw output / unreversed / predicted" three-line trace.

#### `load_model(out_dir, device) → GPT`
Identical to `eval/arithmetic_eval.py`'s `load_model`, plus a parameter-count print on the way out. Same `_orig_mod.` prefix stripping; same `weights_only=False`.

#### `main()`
1. Parse CLI.
2. `load_model(args.out_dir, args.device)`.
3. Load `meta.pkl`; extract `stoi`, `itos`, `reversed_`; build `encode`/`decode` closures.
4. Print the regime banner (`Reversed-answer mode`, `Operators trained`).
5. Enter the REPL loop:
   - Read a line. On `EOFError` or `KeyboardInterrupt`, exit cleanly.
   - On `q` / `quit` / `exit`, exit.
   - On empty input, continue.
   - **Vocab validation**: any character not in `stoi` triggers a friendly error and the loop continues. Avoids cryptic `KeyError` crashes.
   - **Auto-append `'='`** if the user forgot it — the model is trained to start emitting the answer only after seeing `=`.
   - Encode → `model.generate(..., temperature=args.temperature, top_k=None)` under `torch.no_grad()` → decode → cut at first newline.
   - Parse via `parse_answer`.
   - **Best-effort true-answer computation**: `eval(expr, {"__builtins__": {}}, {})` with an empty builtins namespace as a minor sandboxing measure. Falls through silently on failure.
   - Print: raw output (if reversed), unreversed (if reversed), predicted, and true with a ✓ / ✗ mark.

### Cross-file connections

- Reads `data/arithmetic/meta.pkl` via hard-coded relative path (project root assumed).
- Reads `ckpt.pt` from `--out_dir`.
- Imports `GPT`, `GPTConfig` from `model.py`.

### Watch-outs

- **`eval()` with empty builtins** prevents `import` and most attribute attacks but **does not** make `eval` truly safe. Since the REPL only accepts characters in the project's tiny vocab, the surface is small anyway, but don't repurpose this code to evaluate untrusted strings.
- **Integer division mismatch**: the model is trained on `/` meaning `//`. The REPL's truth-computation uses raw `/`, which in Python is **float division**. Lines around the comparison try `.replace('//', '/')` etc., but the underlying truth eval is still float-flavored — for `100/7` Python gives `14.28...` while the model gives `14`. This means the ✓ / ✗ mark in the REPL can be misleading for `/` and `%`. The `eval/arithmetic_eval.py` script uses `//` properly; for trusted evaluation use that, not the REPL's mark.

---

## 6. `plot_loss.py`

### Purpose

Parses one or more training log files and produces a side-by-side train+val loss plot. Designed to overlay multiple runs for ablation comparison — call with multiple log files and matching `--labels`.

### How to run

Single run:

```
python plot_loss.py logs/path_a_huge.log -o results/loss.png
```

Overlay multiple runs:

```
python plot_loss.py logs/*.log --labels "small" "medium" "huge"
```

### Why the encoding handling matters

Logs from `train.py` come in different encodings depending on how the run was launched:

- Linux / macOS / modern PowerShell with `-Encoding UTF8`: plain UTF-8.
- Windows PowerShell `*>` redirect: UTF-16-LE with BOM.
- Other tools: UTF-16-BE with BOM, UTF-8 with BOM.

The script auto-detects from BOM bytes and decodes accordingly. Without this, a Windows-redirected log would parse as garbage and the script would silently produce an empty plot.

### Module-level constants

| Name | Definition | Meaning |
|---|---|---|
| `STEP_RE` | `re.compile(r"step\s+(\d+):\s+train loss\s+([\d.]+),\s+val loss\s+([\d.]+)")` | Regex that captures Karpathy's nanoGPT eval-line format. Groups: step number, train loss, val loss. |

### Functions

#### `read_log_text(path) → str`
Robust read with BOM-based encoding detection.

1. Read raw bytes.
2. Check first 2–3 bytes against UTF-16-LE BOM (`\xff\xfe`), UTF-16-BE BOM (`\xfe\xff`), or UTF-8 BOM (`\xef\xbb\xbf`). Decode accordingly, then strip any leading `\ufeff` (the BOM as a character) that survived decoding.
3. No BOM: try UTF-8 first, fall back to UTF-16-LE on `UnicodeDecodeError`.

All decodes use `errors='replace'` (except the optimistic UTF-8 try) so a few bad bytes don't kill the entire log.

#### `parse_log(path) → (steps, train, val)`
1. `read_log_text(path)` to get the full string.
2. Split on lines, apply `STEP_RE.search` to each, append captured groups to three parallel lists.
3. Return three lists.

Returns empty lists if no matches found — `main` then warns and may exit nonzero.

#### `main()`
1. Parse CLI: positional `logs` (one or more), optional `--labels`, `-o/--output`, `--title`, `--logy`.
2. Validate `--labels` length matches `logs` if provided; else derive labels from filename stems.
3. Create a 1×2 figure (`figsize=(13, 5)`) with shared y-axis. Left subplot = train loss; right = val loss. `tab10` colormap for run colors.
4. For each log + label pair:
   - Parse log.
   - Skip and warn if empty.
   - Plot train and val curves.
   - Annotate the final val-loss value next to the rightmost point of the val curve (small text, color-matched).
5. If no log produced any data, print a detailed error to stderr (including a hint about UTF-16 encoding) and exit with code 2.
6. Style both subplots: x-label `iteration`, individual titles, grid at alpha 0.3, legend top-right, optional log-y.
7. y-label `cross-entropy loss` on the left subplot only (shared axis).
8. Add a figure-level suptitle.
9. Ensure the output directory exists, save at 150 dpi with `bbox_inches='tight'`.

### CLI argument reference

| Arg | Default | Meaning |
|---|---|---|
| `logs` (positional) | required | One or more training log files. |
| `--labels` | filename stems | Labels for legend, one per log. |
| `-o`, `--output` | `loss_curves.png` | Output image path. Parent directory auto-created. |
| `--title` | `'Training Loss Curves'` | Figure suptitle. |
| `--logy` | `False` | If set, log-scale y-axis. Useful when comparing runs that converge to very different floors. |

### Cross-file connections

- Reads log files produced by Karpathy `train.py` (whose eval lines look like `step 1000: train loss 1.421, val loss 1.487`).
- Writes a PNG. `app.py` reads `results/path_a_huge_loss.png` to embed it in the dashboard tab.

### Watch-outs

- **The regex is fragile**: if Karpathy's log format changes, parsing returns empty lists silently. The `WARNING` and exit-code-2 path is the only safeguard.
- **`tab10` has 10 colors**, so overlaying more than 10 runs cycles. Add a different colormap if you ever need more.
- **The y-axis is shared**, which makes train and val curves directly comparable on the same scale — but for runs with very different loss magnitudes, the smaller-loss run looks flat. Use `--logy` then.

---

## 7. `app.py`

### Purpose

Streamlit demo for the math GPT. Four tabs:

1. **Live demo** — type a problem, see the model's answer beside the truth.
2. **Results** — the 3-row ablation table.
3. **Per-operator** — per-operator and per-chain-length accuracy from the flagship eval.
4. **About** — what the project is and what's built vs reused.

Designed to be projected during the defense — the example buttons in Tab 1 are pre-loaded with the showpieces (`99**4=`, `99*99=`, etc.).

### How to run

```
streamlit run app.py
```

Then open `http://localhost:8501`.

### Imports of note

```python
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from model import GPTConfig, GPT
```

Adds project root to `sys.path` so `from model import ...` works regardless of cwd. (Streamlit's cwd handling is finicky.)

### Page setup

`st.set_page_config(page_title="Math nanoGPT", page_icon="🔢", layout="wide")` — wide layout because the 4-column metrics row needs the room.

### Module-level (non-function) UI

Set up before any tabs:

- Title and caption.
- Sidebar (`with st.sidebar`): `out_dir` text input (defaults `"out-path-a-huge"`), `temperature` slider (0.0–1.0, step 0.05, default 0.1), `max_new_tokens` slider (5–50, default 25), and an "About" caption block linking nanoGPT and citing Lee et al.
- After model load, a 4-column metrics row: model size in M params, device, number of operators, vocab size.
- Tab declaration: `tab_demo, tab_results, tab_per_op, tab_about = st.tabs([...])`.

### Functions

#### `load_model_and_meta(out_dir) → (model, meta, device, n_params)`
**Cached via `@st.cache_resource`** — Streamlit reruns the entire script on every interaction, so caching is essential. The cache key includes `out_dir`, so switching the sidebar checkpoint directory triggers a one-time reload.

Steps:

1. Pick device: `cuda` if available, else `cpu`.
2. Load `data/arithmetic/meta.pkl`.
3. `torch.load(ckpt_path, map_location=device, weights_only=False)`.
4. Build `GPT(GPTConfig(**ckpt["model_args"]))`.
5. **Strip `_orig_mod.` prefix** from state-dict keys — same as the eval and sample scripts.
6. `model.load_state_dict(state); model.to(device).eval()`.
7. Compute total params in millions for the header metric.
8. Return `(model, meta, device, n_params)`.

#### `parse_answer(s, reversed_) → (int | None, str)`
Identical to the version in `sample_arithmetic.py`. Returns both the parsed int and the un-reversed string for the "How the model produced this" expander in Tab 1.

#### `compute_true_answer(expr) → int | None`
Computes the ground-truth answer using Python `eval`, with two safety measures:

1. **Integer division**: replaces `/` with `//` (carefully — the inline comment notes `//` never appears in user input because the model never sees it). This matches the model's training distribution exactly, unlike `sample_arithmetic.py`'s loose handling.
2. **Restricted namespace**: `eval(normalized, {"__builtins__": {}}, {})` — no builtins, no locals.

Returns `None` on failure rather than raising.

#### `predict(model, meta, device, expr, max_new_tokens=25, temperature=0.1) → dict`
Decorated with `@torch.no_grad()`. The full inference function.

1. Extract `stoi`, `itos`, `reversed_` from `meta`.
2. **Normalize prompt**: append `=` if missing.
3. **Vocab validation**: any character not in `stoi` returns `{"error": ...}` instead of running. Caller checks for this key.
4. Build local `encode` / `decode` closures.
5. Encode prompt to a `(1, T)` tensor on `device`.
6. `model.generate(x, max_new_tokens, temperature, top_k=None)`.
7. Decode, slice off the prompt, cut at the first `\n`.
8. Parse via `parse_answer`.
9. Compute true answer via `compute_true_answer(prompt[:-1])` (strip the trailing `=`).
10. Return a dict with `prompt`, `raw`, `unreversed`, `predicted`, `true`, `correct`, `reversed`.

### Tab structure

#### Tab 1 — Live demo

- Subheader and brief instructions listing the 10 supported operators.
- Pre-loaded example buttons in a 4-column grid: `12+34=`, `99**3=`, `76*43=`, `50<<5=`, `98/7=`, `77%9=`, `99|3=`, `99**4=`. Clicking sets `st.session_state.input_expr`.
- Free-form text input pre-populated from `st.session_state.input_expr`.
- Compute button:
  - Calls `predict(...)`.
  - If error key present: `st.error`.
  - Else: 3-column metrics row showing predicted, true, and correct/incorrect.
  - "How the model produced this" expander showing the prompt, raw model output (reversed), un-reversed string, and parsed integer — with a one-paragraph caption explaining the reversed-digit trick.

#### Tab 2 — Ablation results

Inline `pd.DataFrame` with three rows: baseline (small naive), medium, huge (flagship). Columns: Run, Reversed, Operators, Params, Steps, Val loss, Accuracy.

Followed by a markdown commentary block reading the rows (baseline → medium isolates reversal + scale; medium → huge isolates more operators + 18× scale). Also explains the val-loss plateau at ~1.21 as the irreducible entropy of operand tokens (which are random by design) — so accuracy is the truer success metric.

Loads `results/path_a_huge_loss.png` if it exists (via `os.path.exists` check) and displays inline with caption.

#### Tab 3 — Per-operator

Inline `pd.DataFrame` of all 10 operators with their accuracies, sorted descending (so `/` at the top at 98.2%, `*` at the bottom at 69.5%).

Then a second smaller dataframe with per-chain-length accuracy (2 operators: 89.6%, 3 operators: 87.0%).

Markdown commentary highlighting the **multiplication weakness** — ~20 points below every other operator. Argues this is because multiplication has no shortcuts (unlike bitwise ops), no bounded result range (unlike `%`, `/`), and requires full place-value carrying. The model has learned an approximation, not the algorithm.

#### Tab 4 — About

Static markdown summary:

- What the project shows (89.9% accuracy with three architectural choices: reversal trick, magnitude constraints, capacity + training).
- What's his vs nanoGPT: model/training/configurator are upstream; data generator, eval, configs, demo, study are his.
- Hardware: RTX 4080 Laptop, Windows 11, ~14 hours.

### Cross-file connections

- Reads `data/arithmetic/meta.pkl`.
- Reads `<out_dir>/ckpt.pt` (configurable via sidebar).
- Reads `results/path_a_huge_loss.png` (optional).
- Imports `GPT`, `GPTConfig` from project-root `model.py`.
- The ablation and per-operator tables are **hard-coded constants in the source** — they are not re-computed at app start. If you re-run the eval and accuracies change, the dataframes in this file must be updated manually.

### Watch-outs

- **Streamlit re-runs the whole script on every widget interaction.** `@st.cache_resource` on `load_model_and_meta` is what makes the app usable — without it, every slider change reloads a multi-GB checkpoint.
- **The tables in Tabs 2 and 3 are hard-coded.** Any change in training/eval results requires editing the dataframes in this file by hand.
- **`compute_true_answer` differs from `sample_arithmetic.py`'s truth eval** — this one correctly substitutes `//` for `/`, the REPL version does not. Trust the app's ✓/✗ mark over the REPL's.
- **The sidebar `out_dir` is a free text input**, not a dropdown — typo-vulnerable. A missing checkpoint triggers `FileNotFoundError` which is caught, displayed via `st.error`, and the app calls `st.stop()`.
- **Defense tip preserved from the docstring**: project this on the screen and demo `99**4=` — the model gets it (96,059,601), which is a strong visual moment.

---

## Appendix: shared patterns across the four consumer scripts

Four files load the model and tokenizer the same way: `eval/arithmetic_eval.py`, `sample_arithmetic.py`, `app.py`, plus the same idiom would appear in any new consumer. The shared pattern:

1. `torch.load(ckpt_path, map_location=device, weights_only=False)` — `weights_only=False` is mandatory because the checkpoint contains `model_args` (a dict), not just tensors.
2. `model = GPT(GPTConfig(**ckpt['model_args']))` — reconstruct architecture from the saved config dict.
3. Strip `_orig_mod.` prefix from state-dict keys before `load_state_dict` — needed if training used `torch.compile`. Currently `compile=False` in all your configs, but the strip is harmless if no keys have the prefix, and required if you ever flip it on.
4. `model.to(device).eval()` — eval mode is critical because dropout (here 0) and any future BN-like layer would behave wrong in train mode.
5. Load `data/arithmetic/meta.pkl`; extract `stoi`, `itos`, `reversed_`.
6. Build `encode = lambda s: [stoi[c] for c in s]` and `decode = lambda l: ''.join(itos[i] for i in l)`.

If you add a fifth consumer (e.g. a benchmark script), reuse this exact pattern — it's the implicit interface.
