"""
Path A — medium: char-level GPT on arithmetic with reversed answers.
Larger model, more training. Run on data prepared with REVERSE_ANSWER=True.

~5M params, 15k steps, ~10 min on RTX 4080.

Run:
    python train.py config/path_a_medium.py
"""

# ---- I/O ----
out_dir                  = 'out-path-a-medium'
eval_interval            = 500
eval_iters               = 100
log_interval             = 100
always_save_checkpoint   = False        # only save on val-loss improvement

# ---- wandb ----
wandb_log     = False
wandb_project = 'math-gpt'
wandb_run_name = 'path-a-medium'

# ---- data ----
dataset                       = 'arithmetic'
gradient_accumulation_steps   = 1
batch_size                    = 64
block_size                    = 128

# ---- model: ~5M params (vs 0.79M for small) ----
n_layer = 6
n_head  = 8         # 256 / 8 = 32 head dim
n_embd  = 256
dropout = 0.0
bias    = False

# ---- optimizer ----
learning_rate = 1e-3
max_iters     = 15000
weight_decay  = 1e-1
beta1         = 0.9
beta2         = 0.99
grad_clip     = 1.0

# ---- LR schedule ----
decay_lr        = True
warmup_iters    = 200
lr_decay_iters  = 15000
min_lr          = 1e-4

# ---- system ----
device  = 'cuda'
dtype   = 'bfloat16'
compile = False