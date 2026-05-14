"""
Path A — HUGE: arithmetic dataset with all 10 operators, 1 billion samples.

Operators:
    Arithmetic:    + - * / %
    Exponent:      **
    Bitwise:       | &
    Shifts:        >> <<

Constraints applied so the model can actually learn:
    - Division/modulus: b in [1, MAX_OPERAND]    (no zero divisor)
    - Exponentiation:  b in [0, MAX_EXP]         (cap to keep results < 10 digits)
    - Shifts:          b in [0, MAX_SHIFT]       (cap so a<<b stays < 10 digits)

Strategy:
    Streaming generation (write to disk as we go) and chunked encoding,
    so 1B samples doesn't blow up RAM. Total disk after encoding: ~25 GB
    (input.txt: ~12 GB, train.bin + val.bin: ~24 GB combined).
    You can delete input.txt after — it's not needed for training.

Run from project root:
    python data/arithmetic/prepare.py
"""
import os
import time
import random
import pickle
import numpy as np

# ----------------------- Configuration -----------------------
NUM_SAMPLES    = 1_000_000_000   # 1 billion. Set to 200_000_000 for a faster ~10-min run.
# How many problems to make the code above is about in case i forgot
TRAIN_FRAC     = 0.99            # tiny val split why? beacuse the data is  plenty when train data is huge
# 99% for training, 1% for testing is enuagh
SEED           = 42                 

ARITH_OPS_FOR_CHAIN = ['+', '-', '*']
ALL_OPS        = ['+', '-', '*', '/', '%', '**', '|', '&', '>>', '<<']
MAX_OPERAND    = 99
# Numbers stay between 0 and 99 beacuse if we do 99** it will become a 10 digit number which is huge on my notebook
MAX_SHIFT      = 16              # 99 << 16 = 6,488,064 (7 digits)
MAX_EXP        = 4               # 99 ** 4 = 96,059,601 (8 digits)
P_SINGLE       = 0.6             # 60% single-op (any of the 10 ops)
# 60% of problems are single-operator beacuse chain are harder and we want the model to learn single the genrlize to chain oprations 
P_3_OPS        = 0.1             # 10% 3-op chains (arith only)No algebra or complex math functions for now
# 10% have 3 operators (like a+b*c-d)
#  # remaining 30% = 2-op chains
REVERSE_ANSWER = True # write answer digits in reverse for easier learning beacuse models at first dont know how to reade from right to left as humans and we want it genrlize well
# -------------------------------------------------------------
# -------------------------------------------------------------
random.seed(SEED)

"""
Purpose
The simplest function in the program. Given two numbers and an operator, it returns the answer.
Inputs
a — the first number (e.g., 7)
op — a string with the operator (e.g., "+" or "**")
b — the second number (e.g., 5)
Output
A single number — the result of the operation.
How It Works
It's basically a long if-else ladder. 
The function asks: "Is the operator +? If yes, return a + b. 
Otherwise, is it -? If yes, return a - b..." and so on for all 10 operators.
"""
def compute_single(a, op, b):
    if op == '+':  return a + b
    if op == '-':  return a - b
    if op == '*':  return a * b
    if op == '/':  return a // b           # integer division No decemals much easier for the AI to learn.
    if op == '%':  return a % b
    if op == '**': return a ** b
    if op == '|':  return a | b
    if op == '&':  return a & b
    if op == '>>': return a >> b
    if op == '<<': return a << b
    raise ValueError(op)


def compute_chain(operands, operators):
    """Standard precedence: * before + and -."""
    nums = [operands[0]]
    rem = []
    for i, op in enumerate(operators):
        if op == '*':
            nums[-1] *= operands[i + 1]
        else:
            rem.append(op)
            nums.append(operands[i + 1])
    res = nums[0]
    for i, op in enumerate(rem):
        res = res + nums[i + 1] if op == '+' else res - nums[i + 1]
    return res


def format_answer(result):
    s = str(result)
    if not REVERSE_ANSWER:
        return s
    if s.startswith('-'):
        return '-' + s[1:][::-1]
    return s[::-1]


def random_expression():
    r = random.random()

    if r < P_SINGLE:
        op = random.choice(ALL_OPS)
        a  = random.randint(0, MAX_OPERAND)
        if op in ('/', '%'):
            b = random.randint(1, MAX_OPERAND)        # avoids zero divisor
        elif op == '**':
            b = random.randint(0, MAX_EXP)
        elif op in ('>>', '<<'):
            b = random.randint(0, MAX_SHIFT)
        else:
            b = random.randint(0, MAX_OPERAND)
        result = compute_single(a, op, b)
        expr = f"{a}{op}{b}"
    else:
        n_ops = 3 if r < P_SINGLE + P_3_OPS else 2
        operands  = [random.randint(0, MAX_OPERAND) for _ in range(n_ops + 1)]
        operators = [random.choice(ARITH_OPS_FOR_CHAIN) for _ in range(n_ops)]
        result = compute_chain(operands, operators)
        expr = str(operands[0])
        for i, op in enumerate(operators):
            expr += op + str(operands[i + 1])

    return f"{expr}={format_answer(result)}"


def main():
    out_dir    = os.path.dirname(os.path.abspath(__file__))
    input_path = os.path.join(out_dir, "input.txt")
    train_path = os.path.join(out_dir, "train.bin")
    val_path   = os.path.join(out_dir, "val.bin")

    # ---- Stream-generate samples to disk ----
    print(f"Generating {NUM_SAMPLES:,} samples...")
    print(f"  ALL_OPS:        {ALL_OPS}")
    print(f"  MAX_OPERAND:    {MAX_OPERAND}")
    print(f"  MAX_SHIFT:      {MAX_SHIFT}")
    print(f"  MAX_EXP:        {MAX_EXP}")
    print(f"  REVERSE_ANSWER: {REVERSE_ANSWER}")
    print()

    t0 = time.time()
    with open(input_path, 'w', buffering=8 * 1024 * 1024) as f:
        for i in range(NUM_SAMPLES):
            f.write(random_expression())
            f.write('\n')
            if (i + 1) % 10_000_000 == 0:
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed
                eta  = (NUM_SAMPLES - i - 1) / rate
                print(f"  {i+1:>13,} samples  "
                      f"elapsed {elapsed/60:6.1f} min  "
                      f"rate {rate/1e6:5.2f} M/s  "
                      f"ETA {eta/60:6.1f} min")

    file_size = os.path.getsize(input_path)
    print(f"\nGenerated {file_size/1e9:.2f} GB of text "
          f"in {(time.time()-t0)/60:.1f} min")

    # ---- Vocab is known up front; no need to scan data ----
    chars = sorted(set('0123456789+-*/%&|<>=\n'))
    vocab_size = len(chars)
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for i, c in enumerate(chars)}
    print(f"Vocab ({vocab_size}): {chars}")

    # ASCII -> token-id lookup table (vectorized encoding)
    lookup = np.zeros(256, dtype=np.uint16)
    for c, i in stoi.items():
        lookup[ord(c)] = i

    # ---- Stream-encode in chunks ----
    train_bytes = int(TRAIN_FRAC * file_size)
    chunk_size  = 64 * 1024 * 1024   # 64 MB

    print(f"\nEncoding in {chunk_size/1e6:.0f} MB chunks...")
    t1 = time.time()
    bytes_done = 0

    with open(input_path, 'rb') as fin, \
         open(train_path, 'wb') as ftrain, \
         open(val_path,   'wb') as fval:
        while True:
            chunk = fin.read(chunk_size)
            if not chunk:
                break
            arr = np.frombuffer(chunk, dtype=np.uint8)
            encoded = lookup[arr]    # vectorized, returns uint16

            chunk_end = bytes_done + len(chunk)
            if chunk_end <= train_bytes:
                encoded.tofile(ftrain)
            elif bytes_done >= train_bytes:
                encoded.tofile(fval)
            else:
                # chunk straddles the train/val boundary
                split = train_bytes - bytes_done
                encoded[:split].tofile(ftrain)
                encoded[split:].tofile(fval)

            bytes_done = chunk_end

    print(f"Encoding done in {(time.time()-t1)/60:.1f} min")
    print(f"  train.bin: {os.path.getsize(train_path)/1e9:.2f} GB")
    print(f"  val.bin:   {os.path.getsize(val_path)/1e9:.2f} GB")

    # ---- Save meta ----
    with open(os.path.join(out_dir, "meta.pkl"), "wb") as f:
        pickle.dump({
            "vocab_size":     vocab_size,
            "itos":           itos,
            "stoi":           stoi,
            "reverse_answer": REVERSE_ANSWER,
            "max_operand":    MAX_OPERAND,
            "max_shift":      MAX_SHIFT,
            "max_exp":        MAX_EXP,
            "all_ops":        ALL_OPS,
        }, f)
    print(f"Saved meta.pkl")

    # ---- Disk hint ----
    print(f"\nNote: input.txt is {file_size/1e9:.1f} GB and is NOT needed for training.")
    print(f"You can delete it to free up disk: del {input_path}")


if __name__ == "__main__":
    main()