"""
Path A — small + reversed: same architecture as path_a_small (0.79M params,
5000 steps), but trained on data prepared with REVERSE_ANSWER=True.

The point: isolate the *reversal trick* effect from the *scale + steps* effect.
Together with path_a_small.py (baseline) and path_a_medium.py, this gives a
clean 3-row ablation for the defense.

Run:
    python train.py config/path_a_small_reversed.py
"""

# ---- I/O ----
out_dir                  = 'out-path-a-small-reversed'   # different from baseline
eval_interval            = 250
eval_iters               = 100
log_interval             = 50
always_save_checkpoint   = False

# ---- wandb ----
wandb_log     = False
wandb_project = 'math-gpt'
wandb_run_name = 'path-a-small-reversed'

# ---- data ----
dataset                       = 'arithmetic'
gradient_accumulation_steps   = 1
batch_size                    = 64
block_size                    = 128

# ---- model: identical to path_a_small.py ----
n_layer = 4
n_head  = 4
n_embd  = 128
dropout = 0.0
bias    = False

# ---- optimizer (identical to path_a_small.py) ----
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
dtype   = 'bfloat16'
compile = False