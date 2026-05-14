"""
Streamlit demo for Math nanoGPT.

Three panels:
  1. Live calculator — type a problem, see model's answer compared to truth
  2. Project metrics dashboard — headline numbers + ablation table
  3. Per-operator breakdown table from the huge run

Run from project root:
    streamlit run app.py

Then open http://localhost:8501 in your browser.

"""
import os
import sys
import pickle
import pandas as pd
import streamlit as st
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from model import GPTConfig, GPT  # noqa: E402


# -------------------- Page setup --------------------
st.set_page_config(
    page_title="Math nanoGPT",
    page_icon="🔢",
    layout="wide",
)

st.title("🔢 Math nanoGPT")
st.caption("A character-level GPT trained from scratch on synthetic arithmetic. "
           "Graduation project — built on Karpathy's nanoGPT.")


# -------------------- Model loading (cached) --------------------
@st.cache_resource
def load_model_and_meta(out_dir: str):
    """Load model + tokenizer meta. Cached so it only happens once per session."""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Tokenizer / meta
    meta_path = os.path.join("data", "arithmetic", "meta.pkl")
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)

    # Model
    ckpt_path = os.path.join(out_dir, "ckpt.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = GPT(GPTConfig(**ckpt["model_args"]))
    state = ckpt["model"]
    prefix = "_orig_mod."
    for k in list(state.keys()):
        if k.startswith(prefix):
            state[k[len(prefix):]] = state.pop(k)
    model.load_state_dict(state)
    model.to(device).eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6

    return model, meta, device, n_params


# -------------------- Helpers --------------------
def parse_answer(s: str, reversed_: bool):
    s = s.strip()
    if not s:
        return None, s
    if reversed_:
        unrev = ("-" + s[1:][::-1]) if s.startswith("-") else s[::-1]
    else:
        unrev = s
    try:
        return int(unrev), unrev
    except ValueError:
        return None, unrev


def compute_true_answer(expr: str):
    """Compute the true answer using Python's eval, with INTEGER division (//),
    to match the model's training distribution. Returns None on failure."""
    try:
        # Replace single '/' (but not '//') with '//' for integer division.
        # The expressions never contain '//' since the model never sees it.
        normalized = expr.replace("/", "//")
        return eval(normalized, {"__builtins__": {}}, {})
    except Exception:
        return None


@torch.no_grad()
def predict(model, meta, device, expr: str, max_new_tokens: int = 25,
            temperature: float = 0.1):
    stoi, itos = meta["stoi"], meta["itos"]
    reversed_ = meta.get("reverse_answer", False)

    prompt = expr if expr.endswith("=") else expr + "="
    bad = [c for c in prompt if c not in stoi]
    if bad:
        return {"error": f"Characters not in vocab: {sorted(set(bad))}"}

    encode = lambda s: [stoi[c] for c in s]
    decode = lambda l: "".join(itos[i] for i in l)

    x = torch.tensor(encode(prompt), dtype=torch.long, device=device)[None, ...]
    y = model.generate(x, max_new_tokens=max_new_tokens,
                       temperature=temperature, top_k=None)
    completion = decode(y[0].tolist())[len(prompt):]
    if "\n" in completion:
        completion = completion.split("\n", 1)[0]

    predicted, unrev = parse_answer(completion, reversed_)
    true_val = compute_true_answer(prompt[:-1])  # strip '='

    return {
        "prompt":     prompt,
        "raw":        completion,
        "unreversed": unrev,
        "predicted":  predicted,
        "true":       true_val,
        "correct":    (predicted is not None and predicted == true_val),
        "reversed":   reversed_,
    }


# -------------------- Sidebar --------------------
with st.sidebar:
    st.header("⚙️ Settings")
    out_dir = st.text_input("Checkpoint directory", value="out-path-a-huge")
    temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.05,
                            help="0 = greedy, higher = more random")
    max_new_tokens = st.slider("Max output length", 5, 50, 25)

    st.divider()
    st.caption("**About**")
    st.caption("Built on [nanoGPT](https://github.com/karpathy/nanoGPT) "
               "by Andrej Karpathy. The reversed-digit trick is from Lee et al., "
               "*Teaching Arithmetic to Small Transformers*, 2023.")


# -------------------- Load model --------------------
try:
    with st.spinner(f"Loading model from `{out_dir}`..."):
        model, meta, device, n_params = load_model_and_meta(out_dir)
except FileNotFoundError as e:
    st.error(f"Could not find checkpoint: {e}")
    st.stop()

# -------------------- Top metrics --------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Model size", f"{n_params:.1f}M params")
col2.metric("Device",     device.upper())
col3.metric("Operators",  len(meta.get("all_ops", [])))
col4.metric("Vocab size", meta["vocab_size"])


# -------------------- Tabs --------------------
tab_demo, tab_results, tab_per_op, tab_about = st.tabs(
    ["🧮 Live demo", "📊 Results", "🔬 Per-operator", "📖 About"]
)


# ----- Tab 1: Live demo -----
with tab_demo:
    st.subheader("Try the model")
    st.caption("Type an arithmetic problem with operands in [0, 99]. "
               "Supported operators: + − × ÷ % ** | & << >>")

    examples = [
        "12+34=", "99**3=", "76*43=", "50<<5=",
        "98/7=", "77%9=", "99|3=", "99**4=",
    ]
    cols = st.columns(4)
    for i, ex in enumerate(examples):
        if cols[i % 4].button(ex, use_container_width=True):
            st.session_state.input_expr = ex

    expr = st.text_input("Or type your own:",
                         value=st.session_state.get("input_expr", "12+34="),
                         key="user_input")

    if st.button("Compute", type="primary", use_container_width=True):
        with st.spinner("Generating..."):
            result = predict(model, meta, device, expr,
                             max_new_tokens=max_new_tokens,
                             temperature=temperature)

        if "error" in result:
            st.error(result["error"])
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Model predicted", result["predicted"]
                      if result["predicted"] is not None else "—")
            c2.metric("True answer",     result["true"]
                      if result["true"] is not None else "—")
            c3.metric("Result",
                      "✅ correct" if result["correct"]
                      else "❌ incorrect")

            with st.expander("How the model produced this"):
                st.code(f"Prompt sent to model:    {result['prompt']}\n"
                        f"Raw output (reversed):   {result['raw']}\n"
                        f"After un-reversing:      {result['unreversed']}\n"
                        f"Parsed as integer:       {result['predicted']}",
                        language="text")
                st.caption("The model was trained to output answer digits "
                           "in **reverse order** (least-significant first), "
                           "which lets it predict digit-by-digit in the "
                           "natural carry direction of arithmetic.")


# ----- Tab 2: Ablation results -----
with tab_results:
    st.subheader("Ablation across three model scales")

    ablation = pd.DataFrame([
        {"Run":         "baseline (small naive)",
         "Reversed":    "No",
         "Operators":   "+ − ×",
         "Params":      "0.79M",
         "Steps":       "5,000",
         "Val loss":    1.636,
         "Accuracy":    "0.8%"},
        {"Run":         "medium",
         "Reversed":    "Yes",
         "Operators":   "+ − ×",
         "Params":      "4.73M",
         "Steps":       "15,000",
         "Val loss":    1.421,
         "Accuracy":    "51.2%"},
        {"Run":         "huge (flagship)",
         "Reversed":    "Yes",
         "Operators":   "all 10",
         "Params":      "85M",
         "Steps":       "119,000",
         "Val loss":    1.209,
         "Accuracy":    "89.9%"},
    ])
    st.dataframe(ablation, hide_index=True, use_container_width=True)

    st.markdown("""
**Reading the table:**

- **Row 1 → 2**: Adding the reversed-digit trick + 6× model scale takes
  accuracy from near-zero to a working model.
- **Row 2 → 3**: Adding 7 more operators *and* 18× model scale pushes
  accuracy to 89.9% across a far harder task.

The val-loss plateau at ~1.21 is not the model failing to learn — it's
the **irreducible entropy of operand tokens** (which are random by design
and cannot be predicted). Accuracy is the truer measure here.
""")

    img_path = "results/path_a_huge_loss.png"
    if os.path.exists(img_path):
        st.image(img_path, caption="Training loss curve (huge run)")


# ----- Tab 3: Per-operator -----
with tab_per_op:
    st.subheader("Per-operator accuracy on the huge model")
    st.caption("From an eval on 1,000 random held-out problems.")

    per_op = pd.DataFrame([
        {"Operator": "/",  "Description": "Integer division",  "Accuracy": "98.2%"},
        {"Operator": ">>", "Description": "Right shift",       "Accuracy": "96.6%"},
        {"Operator": "%",  "Description": "Modulus",           "Accuracy": "96.0%"},
        {"Operator": "<<", "Description": "Left shift",        "Accuracy": "93.0%"},
        {"Operator": "|",  "Description": "Bitwise OR",        "Accuracy": "92.3%"},
        {"Operator": "-",  "Description": "Subtraction",       "Accuracy": "91.8%"},
        {"Operator": "+",  "Description": "Addition",          "Accuracy": "90.9%"},
        {"Operator": "**", "Description": "Exponentiation",    "Accuracy": "90.3%"},
        {"Operator": "&",  "Description": "Bitwise AND",       "Accuracy": "90.0%"},
        {"Operator": "*",  "Description": "Multiplication",    "Accuracy": "69.5%"},
    ])
    st.dataframe(per_op, hide_index=True, use_container_width=True)

    chain = pd.DataFrame([
        {"Expression length": "2 operators", "Accuracy": "89.6%"},
        {"Expression length": "3 operators", "Accuracy": "87.0%"},
    ])
    st.subheader("Per-chain-length accuracy")
    st.dataframe(chain, hide_index=True, use_container_width=True)

    st.markdown("""
**Key finding:** Multiplication is the hardest single operation by a wide
margin (~20 points lower than every other operator). This is consistent with
multiplication being the *most computational* operation — it has no shortcuts
(unlike `&`, `|` which act bit-by-bit), no bounded result range (unlike `%`,
`/`), and requires full place-value carrying. The model has learned an
*approximation* of the algorithm rather than the algorithm itself.
""")


# ----- Tab 4: About -----
with tab_about:
    st.markdown("""
### What this project shows

A character-level GPT-2-small (85M parameters) trained from scratch on 1 billion
synthetic arithmetic samples can perform 10-operator arithmetic with **89.9% accuracy**
on held-out problems, when:

1. The model outputs digits in **least-significant-first order** (the "reversed answer"
   trick), so prediction matches the natural carry direction of arithmetic.
2. Operations with explosive output magnitudes (`**`, `<<`) are constrained at
   training time.
3. The model is given enough capacity and training to handle variable-length results.

### What I built vs what came from nanoGPT

- **From nanoGPT (unchanged):** model architecture, training loop, configurator
- **Mine:** synthetic data generator with 10 operators, streaming pipeline for
  billion-sample datasets, evaluation harness with per-operator breakdown,
  ablation configs (small / medium / huge), this Streamlit demo, the documented
  comparative study

### Hardware

NVIDIA RTX 4080 Laptop GPU, Windows 11. Flagship run trained for ~14 hours on
24 GB of tokenized data.
""")