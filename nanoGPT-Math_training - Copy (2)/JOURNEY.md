## Path A baseline (path_a_small) — 5/10/2026
- Config: n_layer=4, n_head=4, n_embd=128, block_size=128, 5000 steps
- Params: 0.79M
- Data: 500k synthetic problems, 2-digit operands, 1–3 ops, char-level
- Final val loss: 1.6356 (random baseline: 2.71)
- Hardware: RTX 4080 Laptop, ~1.5 min training time
- Notes: MFU calculation buggy on Windows due to time.time() resolution
- Eval accuracy: [fill in after eval runs]