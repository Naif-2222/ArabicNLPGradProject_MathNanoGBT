"""
Path A — small: char-level GPT on synthetic arithmetic.
Controlled baseline before scaling to LaTeX (Path C).

Run:
    python train.py config/path_a_small.py
"""

# ---- I/O ----
out_dir                  = 'out-path-a-small'
eval_interval            = 250
eval_iters               = 100
log_interval             = 50
always_save_checkpoint   = False        # only save when val loss improves

# ---- wandb (toggle on if you want online logs) ----
wandb_log     = False
wandb_project = 'math-gpt'
wandb_run_name = 'path-a-small'

# ---- data ----
dataset                       = 'arithmetic'
gradient_accumulation_steps   = 1
batch_size                    = 64
block_size                    = 128       # ~10 problems per window

# ---- model: small but real multi-head ----
n_layer = 4
n_head  = 4
n_embd  = 128
dropout = 0.0                # synthetic data is effectively infinite — no overfitting
bias    = False

# ---- optimizer ----
learning_rate = 1e-3
max_iters     = 5000
weight_decay  = 1e-1
beta1         = 0.9
beta2         = 0.99
grad_clip     = 1.0

# ---- LR schedule ----
decay_lr        = True
warmup_iters    = 100
lr_decay_iters  = 5000
min_lr          = 1e-4

# ---- system ----
device  = 'cuda'
dtype   = 'bfloat16'        # 4080 supports it; switch to 'float16' if issues
compile = False             # leave False on Windows — torch.compile is brittle there