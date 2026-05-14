"""
Path A — HUGE: GPT-2 small architecture on full arithmetic dataset.
85M params, ~10 hours overnight training on RTX 4080.

Run:
    python train.py config/path_a_huge.py
"""

# ---- I/O ----
out_dir                  = 'out-path-a-huge'
eval_interval            = 1000
eval_iters               = 200
log_interval             = 100
always_save_checkpoint   = True       # crash safety: overwrite ckpt.pt every eval

# ---- wandb ----
wandb_log     = False
wandb_project = 'math-gpt'
wandb_run_name = 'path-a-huge'

# ---- data ----
dataset                       = 'arithmetic'
gradient_accumulation_steps   = 2     # effective batch = 64
batch_size                    = 32
block_size                    = 256

# ---- model: GPT-2 small (~85M params) ----
n_layer = 12
n_head  = 12
n_embd  = 768                          # 768 / 12 = 64 head dim
dropout = 0.0                          # synthetic data — no overfitting risk
bias    = False

# ---- optimizer ----
learning_rate = 3e-4                   # lower than path A medium — bigger model
max_iters     = 200000                 # ~10 hours target
weight_decay  = 1e-1
beta1         = 0.9
beta2         = 0.95
grad_clip     = 1.0

# ---- LR schedule ----
decay_lr        = True
warmup_iters    = 1000
lr_decay_iters  = 200000
min_lr          = 3e-5

# ---- system ----
device  = 'cuda'
dtype   = 'bfloat16'
compile = False                        # leave False on Windows