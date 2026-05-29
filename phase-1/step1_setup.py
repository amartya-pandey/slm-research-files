"""
Step 1: Model Procurement and Setup
Downloads the TinyStories-1Layer model from HuggingFace and verifies the architecture.
Architecture: 1-layer Transformer, hidden_dim=1024, 16 attention heads.
"""

import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import snapshot_download

# ── Configuration ──────────────────────────────────────────────────────────────
MODEL_ID   = "roneneldan/TinyStories-1Layer-21M"
CACHE_DIR  = "./model_cache"
OUTPUT_DIR = "./outputs"

# The exact test paragraph from Section 5 of the TinyStories paper
TEST_PARAGRAPH = (
    "One day, Lucy asks Tom: 'I am looking for a banana but I can't find it'. "
    "Tom said: 'Let us go to the park, maybe we will find a banana there'. "
    "They both went to the park and saw a big tree."
)

os.makedirs(CACHE_DIR,  exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── Model loading ──────────────────────────────────────────────────────────────
def load_model_and_tokenizer(model_id: str = MODEL_ID, cache_dir: str = CACHE_DIR):
    """Download (or load from cache) the TinyStories-1Layer model and tokenizer."""
    print(f"Loading model: {model_id}")
    print("Downloading tokenizer …")
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)

    print("Downloading model weights …")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        cache_dir=cache_dir,
        output_attentions=True,        # needed for attention extraction
        output_hidden_states=True,     # needed for MLP activation extraction
    )
    model.eval()
    print("Model loaded successfully.")
    return model, tokenizer


# ── Architecture inspection ────────────────────────────────────────────────────
def inspect_architecture(model, tokenizer):
    """Print and verify the model architecture matches the paper's description."""
    print("\n── Model Architecture ──────────────────────────────────────────────")
    print(model.config)

    cfg = model.config
    n_layers = getattr(cfg, "num_hidden_layers",  getattr(cfg, "n_layer",  "?"))
    n_heads  = getattr(cfg, "num_attention_heads", getattr(cfg, "n_head",  "?"))
    hidden   = getattr(cfg, "hidden_size",         getattr(cfg, "n_embd",  "?"))

    print(f"\nVerification:")
    print(f"  Layers:          {n_layers}  (expected 1)")
    print(f"  Attention heads: {n_heads}   (expected 16)")
    print(f"  Hidden dim:      {hidden}    (expected 1024)")

    assert n_layers == 1,  f"Expected 1 layer, got {n_layers}"
    assert n_heads  == 16, f"Expected 16 heads, got {n_heads}"
    assert hidden   == 1024, f"Expected hidden_dim=1024, got {hidden}"
    print("✓ Architecture matches the paper.\n")


# ── Tokenisation helper ────────────────────────────────────────────────────────
def tokenize_paragraph(text: str, tokenizer, verbose: bool = True):
    """Tokenise `text` and optionally print the token list."""
    inputs = tokenizer(text, return_tensors="pt")
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    if verbose:
        print("Tokens:")
        for i, t in enumerate(tokens):
            print(f"  [{i:3d}] {t}")
    return inputs, tokens


# ── Forward pass helper ────────────────────────────────────────────────────────
def forward_pass(model, inputs):
    """Run a forward pass and return the full model output (with attentions + hidden states)."""
    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True, output_hidden_states=True)
    return outputs


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model, tokenizer = load_model_and_tokenizer()
    inspect_architecture(model, tokenizer)

    print("── Test paragraph tokenisation ─────────────────────────────────────")
    inputs, tokens = tokenize_paragraph(TEST_PARAGRAPH, tokenizer)

    print("\n── Running forward pass …")
    outputs = forward_pass(model, inputs)

    # Attention shape: (batch, heads, seq_len, seq_len)
    attn = outputs.attentions[0]   # layer 0
    print(f"Attention matrix shape (layer 0): {attn.shape}")
    # Hidden states: tuple of (batch, seq_len, hidden_dim) for each layer
    print(f"Number of hidden-state snapshots: {len(outputs.hidden_states)}")
    print(f"Hidden state shape per snapshot:  {outputs.hidden_states[0].shape}")

    print("\nSetup complete. Proceed to step_2_attention_heads.py")
