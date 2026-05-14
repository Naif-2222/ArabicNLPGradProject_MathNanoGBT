"""
Path A evaluation: exact-match accuracy on held-out arithmetic problems.

Auto-detects from data/arithmetic/meta.pkl:
  - reverse_answer flag
  - all_ops list  (which operators to evaluate)
  - max_operand, max_shift, max_exp

Reports overall accuracy plus per-operator and per-chain-length breakdown.

Run:
    python eval/arithmetic_eval.py --out_dir out-path-a-huge --num_problems 1000
"""
import os
import sys
import pickle
import argparse
import random
from collections import defaultdict
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from model import GPTConfig, GPT  # noqa: E402


def compute_single(a, op, b):
    if op == '+':  return a + b
    if op == '-':  return a - b
    if op == '*':  return a * b
    if op == '/':  return a // b
    if op == '%':  return a % b
    if op == '**': return a ** b
    if op == '|':  return a | b
    if op == '&':  return a & b
    if op == '>>': return a >> b
    if op == '<<': return a << b
    raise ValueError(op)

#beacuse i always mix Operators are symbols or keywords that define a specific action 
# (e.g., +, -, *), while operands are the data values or variables that the operators act upon.
#In the expression A + B, + is the operator and A and B are the operands.


"""
This function acts as a mini-parser to handle multiplication first.

It initializes a list called nums with the first number.

It loops through the operators. If it sees a *
 it immediately multiplies the last number in the nums array by the next operand (nums[-1] *= operands[i + 1]).

If it sees a + or -, it saves the operator into a rem (remainder) list and adds the next number to nums.

Finally, it loops through the rem list and does the 
addition/subtraction left-to-right.

The "Why": If you evaluate 2 + 3 * 4 straight across, you get 20. This function ensures it gets reduced to 2 + 12, outputting the correct answer: 14.

just to make sure and dont get lost here is a rimnder 


Parentheses, Exponents,
 Multiplication & Division (left-to-right), 
 and Addition & Subtraction (left-to-right)
 PEMDAS
 PEMDAS
"""
def compute_chain(operands, operators):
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


def random_expression(all_ops, max_operand, max_shift, max_exp,
                      p_single=0.6, p_3_ops=0.1):
    """Mirror of the generator in data/arithmetic/prepare.py."""
    arith_ops = [o for o in ['+', '-', '*'] if o in all_ops]
    r = random.random()

    if r < p_single:
        op = random.choice(all_ops)
        a  = random.randint(0, max_operand)
        if op in ('/', '%'):
            b = random.randint(1, max_operand)
        elif op == '**':
            b = random.randint(0, max_exp)
        elif op in ('>>', '<<'):
            b = random.randint(0, max_shift)
        else:
            b = random.randint(0, max_operand)
        result = compute_single(a, op, b)
        expr = f"{a}{op}{b}"
        kind = op
    else:
        n_ops = 3 if r < p_single + p_3_ops else 2
        operands  = [random.randint(0, max_operand) for _ in range(n_ops + 1)]
        operators = [random.choice(arith_ops) for _ in range(n_ops)]
        result = compute_chain(operands, operators)
        expr = str(operands[0])
        for i, op in enumerate(operators):
            expr += op + str(operands[i + 1])
        kind = f"chain-{n_ops}"

    return expr, result, kind


def parse_answer(s, reversed_):
    s = s.strip()
    if not s:
        return None
    if reversed_:
        if s.startswith('-'):
            s = '-' + s[1:][::-1]
        else:
            s = s[::-1]
    try:
        return int(s)
    except ValueError:
        return None


def load_model(out_dir, device):
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = GPT(GPTConfig(**ckpt['model_args']))
    state = ckpt['model']
    prefix = '_orig_mod.'
    for k in list(state.keys()):
        if k.startswith(prefix):
            state[k[len(prefix):]] = state.pop(k)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out_dir',        type=str,   default='out-path-a-huge')
    p.add_argument('--num_problems',   type=int,   default=1000)
    p.add_argument('--max_new_tokens', type=int,   default=20)
    p.add_argument('--temperature',    type=float, default=0.1)
    p.add_argument('--seed',           type=int,   default=1337)
    p.add_argument('--device',         type=str,   default='cuda')
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    model = load_model(args.out_dir, args.device)

    with open(os.path.join('data', 'arithmetic', 'meta.pkl'), 'rb') as f:
        meta = pickle.load(f)
    stoi, itos = meta['stoi'], meta['itos']
    reversed_   = meta.get('reverse_answer', False)
    all_ops     = meta.get('all_ops', ['+', '-', '*'])
    max_operand = meta.get('max_operand', 99)
    max_shift   = meta.get('max_shift', 16)
    max_exp     = meta.get('max_exp', 4)
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda l: ''.join(itos[i] for i in l)

    print(f"Reversed-answer mode: {reversed_}")
    print(f"Operators:            {all_ops}")
    print(f"Max operand:          {max_operand}")
    print(f"Max shift amount:     {max_shift}")
    print(f"Max exponent:         {max_exp}")

    correct = 0
    by_kind = defaultdict(lambda: [0, 0])

    print(f"\nEvaluating on {args.num_problems} held-out problems...\n")
    for i in range(args.num_problems):
        expr, true_result, kind = random_expression(
            all_ops, max_operand, max_shift, max_exp)
        prompt = expr + '='

        x = torch.tensor(encode(prompt), dtype=torch.long, device=args.device)[None, ...]
        with torch.no_grad():
            y = model.generate(x, max_new_tokens=args.max_new_tokens,
                               temperature=args.temperature, top_k=None)
        completion = decode(y[0].tolist())[len(prompt):]
        if '\n' in completion:
            completion = completion.split('\n', 1)[0]

        predicted = parse_answer(completion, reversed_)
        ok = (predicted == true_result)
        correct += int(ok)
        by_kind[kind][1] += 1
        if ok:
            by_kind[kind][0] += 1

        if i < 12:
            mark = 'OK ' if ok else 'XX '
            print(f"  {mark} {prompt}{completion!s:<18s}  -> parsed={predicted}, true={true_result}")

    total = args.num_problems
    print(f"\n=== Results ===")
    print(f"Overall: {correct}/{total} = {100 * correct / total:.1f}%")
    print(f"\nPer-operator (single-op samples):")
    singles = [k for k in by_kind if not k.startswith('chain')]
    chains  = [k for k in by_kind if k.startswith('chain')]
    op_order = ['+', '-', '*', '/', '%', '**', '|', '&', '>>', '<<']
    for k in op_order:
        if k in by_kind:
            c, t = by_kind[k]
            print(f"  {k:<3s}  {c}/{t} = {100*c/t:.1f}%")
    print(f"\nPer-chain-length (chained samples):")
    for k in sorted(chains):
        c, t = by_kind[k]
        print(f"  {k:<8s}  {c}/{t} = {100*c/t:.1f}%")


if __name__ == '__main__':
    main()