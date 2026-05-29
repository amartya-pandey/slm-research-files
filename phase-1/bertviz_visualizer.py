"""
BertViz Interactive Attention Visualizer
─────────────────────────────────────────
Produces interactive HTML attention visualisations using the BertViz library
(Vig 2019).  Works inside Jupyter notebooks.

Usage:
    from bertviz_visualizer import show_head_view, show_model_view
    show_head_view(model, tokenizer, TEST_PARAGRAPH)
"""

from step1_setup import (
    load_model_and_tokenizer,
    tokenize_paragraph,
    TEST_PARAGRAPH,
)


def _get_bertviz_inputs(tokenizer, text: str):
    """Tokenise and return token strings + model inputs compatible with BertViz."""
    inputs = tokenizer(text, return_tensors="pt")
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    return inputs, tokens


def show_head_view(model, tokenizer, text: str = TEST_PARAGRAPH):
    """
    Render BertViz head-view (per-head attention) inline in a Jupyter cell.

    Requires: `pip install bertviz`
    Run inside: `jupyter notebook` or `jupyter lab`
    """
    try:
        from bertviz import head_view
    except ImportError:
        print("BertViz not installed.  Run: pip install bertviz")
        return

    import torch
    inputs, tokens = _get_bertviz_inputs(tokenizer, text)

    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)

    # BertViz expects a list of (batch, heads, seq, seq) tensors, one per layer
    attention = list(outputs.attentions)   # 1-layer model → list of length 1

    head_view(attention, tokens)


def show_model_view(model, tokenizer, text: str = TEST_PARAGRAPH):
    """
    Render BertViz model-view (all heads collapsed into a single view).

    Requires: `pip install bertviz`
    """
    try:
        from bertviz import model_view
    except ImportError:
        print("BertViz not installed.  Run: pip install bertviz")
        return

    import torch
    inputs, tokens = _get_bertviz_inputs(tokenizer, text)

    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)

    attention = list(outputs.attentions)
    model_view(attention, tokens)


def export_attention_html(model, tokenizer, text: str = TEST_PARAGRAPH,
                           save_path: str = "outputs/attention_view.html"):
    """
    Save BertViz head-view as a standalone HTML file (no Jupyter required).
    """
    try:
        from bertviz import head_view
        from bertviz.transformers_neuron_view import show  # noqa
    except ImportError:
        print("BertViz not installed.  Run: pip install bertviz")
        return

    import torch
    inputs, tokens = _get_bertviz_inputs(tokenizer, text)

    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)

    attention = list(outputs.attentions)
    # head_view returns an HTML widget; extract the raw HTML string
    widget = head_view(attention, tokens, html_action="return")
    html = getattr(widget, "data", str(widget))

    import os
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w") as f:
        f.write(html)
    print(f"Attention HTML saved to: {save_path}")


# ── Standalone demo ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading model for BertViz demo …")
    model, tokenizer = load_model_and_tokenizer()
    export_attention_html(
        model, tokenizer, TEST_PARAGRAPH,
        save_path="outputs/attention/bertviz_head_view.html",
    )
    print("Open the HTML file in a browser to explore attention interactively.")
    print("Or call show_head_view() inside a Jupyter notebook for live interaction.")
