"""
Step 3: Replicating MLP Neuron Activations (Li et al. methodology)
───────────────────────────────────────────────────────────────────
Feeds ~20 TinyStories short stories through the 1-layer model, logs every
(token, neuron) activation pair, then identifies "specialist" neurons:

  • Pronoun-subject detector
  • Adjective detector
  • Protagonist-introduction detector
"""

import os
import re
import json
import torch
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm
from datasets import load_dataset
from step1_setup import load_model_and_tokenizer, OUTPUT_DIR

matplotlib.rcParams.update({"font.family": "monospace", "font.size": 8})

# ── Configuration ──────────────────────────────────────────────────────────────
TOP_K_TOKENS     = 20       # top activating tokens to inspect per neuron
N_STORIES        = 20       # number of stories to process
MAX_STORY_TOKENS = 500      # truncation guard per story
TARGET_TOKEN_CTX = 512      # safety max for tokeniser

# Linguistic categories (used for classification only; no external NLP library needed)
SUBJECT_PRONOUNS  = {"he", "she", "they", "i", "we", "it", "tom", "lucy",
                     "anna", "ben", "max", "lily", "jack", "mia"}
ADJECTIVES        = {
    "big", "small", "happy", "sad", "old", "new", "good", "bad", "little",
    "great", "long", "short", "nice", "pretty", "funny", "soft", "hard",
    "bright", "dark", "loud", "quiet", "warm", "cold", "hot", "wet", "dry",
    "clean", "dirty", "fast", "slow", "tall", "wide", "thin", "thick",
    "red", "blue", "green", "yellow", "white", "black", "brown", "purple",
    "tiny", "huge", "fluffy", "scared", "angry", "tired", "hungry", "sick",
}
INTRO_SIGNALS     = {"once", "one", "there", "a", "an", "this"}   # story-opener tokens


# ── Hook-based activation capture ─────────────────────────────────────────────

class ActivationRecorder:
    """
    Registers a forward hook on the MLP intermediate layer to record the
    post-activation values for every token in a batch.

    Works with both GPT-2-style (MLP.act) and GPT-Neo-style architectures.
    """

    def __init__(self, model):
        self.model = model
        self.hook  = None
        self.activations: list[torch.Tensor] = []   # list of (seq_len, d_mlp)

    def _find_mlp_activation_module(self):
        """Locate the non-linearity module inside the first (and only) MLP block."""
        # Try common attribute paths across GPT-2 / GPT-Neo / GPT-J variants
        layer = None
        for attr in ["transformer.h", "model.layers", "gpt_neox.layers",
                     "model.h", "transformer.blocks"]:
            parts = attr.split(".")
            obj = self.model
            try:
                for p in parts:
                    obj = getattr(obj, p)
                layer = obj[0]   # first (and only) transformer block
                break
            except AttributeError:
                continue

        if layer is None:
            raise RuntimeError("Cannot locate transformer layer 0.")

        # Try to find the MLP sub-module
        for mlp_attr in ["mlp", "feed_forward", "ff"]:
            mlp = getattr(layer, mlp_attr, None)
            if mlp is not None:
                break
        if mlp is None:
            raise RuntimeError("Cannot locate MLP sub-module.")

        # Try to hook just after the non-linearity (intermediate projection)
        for act_attr in ["act", "gelu", "relu", "c_fc", "dense_h_to_4h"]:
            act_module = getattr(mlp, act_attr, None)
            if act_module is not None:
                return act_module

        # Fallback: hook the whole MLP and capture its output
        return mlp

    def register(self):
        module = self._find_mlp_activation_module()

        def hook_fn(module, input, output):
            # output can be (batch, seq_len, d_mlp) or just a tensor
            if isinstance(output, tuple):
                output = output[0]
            self.activations.append(output.detach().cpu())

        self.hook = module.register_forward_hook(hook_fn)

    def clear(self):
        self.activations.clear()

    def remove(self):
        if self.hook is not None:
            self.hook.remove()

    def get_stacked(self) -> torch.Tensor:
        """Return (total_tokens, d_mlp) after processing all stories."""
        return torch.cat(self.activations, dim=1).squeeze(0)   # (total_tokens, d_mlp)


# ── Data loading ───────────────────────────────────────────────────────────────

def load_stories(n: int = N_STORIES) -> list[str]:
    """Stream the first `n` stories from the TinyStories validation set."""
    print(f"Loading {n} stories from TinyStories (validation split) …")
    ds = load_dataset("roneneldan/TinyStories",
                      split="validation", streaming=True)
    stories = []
    for item in ds:
        text = item.get("text", "")
        if text.strip():
            stories.append(text)
        if len(stories) >= n:
            break
    print(f"  Loaded {len(stories)} stories.")
    return stories


# ── Forward pass over a batch of stories ──────────────────────────────────────

def collect_activations(model, tokenizer,
                        stories: list[str],
                        recorder: ActivationRecorder):
    """
    Tokenise each story individually and run a forward pass, accumulating
    MLP activations and the corresponding token strings.
    """
    all_tokens: list[str] = []

    model.eval()
    recorder.register()

    with torch.no_grad():
        for story in tqdm(stories, desc="Processing stories"):
            inputs = tokenizer(
                story,
                return_tensors="pt",
                max_length=TARGET_TOKEN_CTX,
                truncation=True,
            )
            recorder.clear()
            model(**inputs)
            seq_len = inputs["input_ids"].shape[1]
            tok_ids = inputs["input_ids"][0].tolist()
            tokens  = tokenizer.convert_ids_to_tokens(tok_ids)
            all_tokens.extend(tokens)

    recorder.remove()
    activations = recorder.get_stacked()   # (total_tokens, d_mlp)
    print(f"\nTotal tokens processed : {activations.shape[0]}")
    print(f"MLP intermediate dim   : {activations.shape[1]}")
    return activations, all_tokens


# ── Li et al.: top-k token analysis per neuron ────────────────────────────────

def get_top_tokens_per_neuron(activations: torch.Tensor,
                               tokens: list[str],
                               top_k: int = TOP_K_TOKENS) -> dict:
    """
    For every MLP neuron, find the `top_k` tokens with the highest activation.

    Returns: { neuron_idx: [ (token, activation_value), … ] }
    """
    act_np = activations.numpy()   # (n_tokens, d_mlp)
    n_neurons = act_np.shape[1]
    result = {}
    for n in range(n_neurons):
        neuron_acts = act_np[:, n]
        top_indices = np.argsort(neuron_acts)[::-1][:top_k]
        result[n] = [
            (tokens[i].replace("Ġ", "").replace("▁", ""), float(neuron_acts[i]))
            for i in top_indices
            if i < len(tokens)
        ]
    return result


# ── Neuron classification ──────────────────────────────────────────────────────

def score_neuron_for_category(top_tokens: list[tuple], category_set: set,
                               top_k: int = 10) -> float:
    """
    Fraction of the `top_k` highest-activating tokens that belong to `category_set`.
    """
    hits = sum(
        1 for tok, _ in top_tokens[:top_k]
        if tok.lower() in category_set
    )
    return hits / top_k


def classify_specialist_neurons(top_tokens_per_neuron: dict,
                                  top_k: int = 10,
                                  threshold: float = 0.35) -> dict:
    """
    Return the best-scoring neuron for each of the three target categories.
    """
    categories = {
        "pronoun_subject":        SUBJECT_PRONOUNS,
        "adjective_detector":     ADJECTIVES,
        "protagonist_intro":      INTRO_SIGNALS,
    }
    specialists = {}
    for cat_name, cat_set in categories.items():
        best_neuron, best_score = -1, -1.0
        for neuron_idx, token_list in top_tokens_per_neuron.items():
            score = score_neuron_for_category(token_list, cat_set, top_k)
            if score > best_score:
                best_score, best_neuron = score, neuron_idx
        specialists[cat_name] = {
            "neuron":      best_neuron,
            "score":       best_score,
            "top_tokens":  top_tokens_per_neuron[best_neuron][:top_k],
            "passed":      best_score >= threshold,
        }
        status = "✓" if best_score >= threshold else "✗"
        print(f"  {status}  [{cat_name}]  neuron {best_neuron}  "
              f"(category purity = {best_score:.2f})")
    return specialists


# ── Visualisation ──────────────────────────────────────────────────────────────

def plot_neuron_activation_bar(neuron_idx: int, top_tokens: list[tuple],
                                category_set: set, title: str,
                                ax=None, save_path: str = None):
    """Horizontal bar chart of the top activating tokens for one neuron."""
    tokens_str  = [t for t, _ in top_tokens]
    values      = [v for _, v in top_tokens]
    colors      = ["#2196F3" if t.lower() in category_set else "#BDBDBD"
                   for t in tokens_str]

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(7, 6))

    y_pos = range(len(tokens_str) - 1, -1, -1)
    ax.barh(list(y_pos), values, color=colors, edgecolor="white")
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(tokens_str, fontsize=9)
    ax.set_xlabel("Activation value")
    ax.set_title(f"Neuron {neuron_idx}\n{title}", fontsize=10)
    ax.axvline(0, color="k", linewidth=0.6)

    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color="#2196F3", label="Category token"),
        Patch(color="#BDBDBD", label="Other token"),
    ], fontsize=8, loc="lower right")

    if standalone:
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"  Saved: {save_path}")
        plt.show()


def plot_all_specialist_neurons(specialists: dict, save_path: str = None):
    """Side-by-side panels for all three specialist neurons."""
    n   = len(specialists)
    fig, axes = plt.subplots(1, n, figsize=(8 * n, 7))

    titles = {
        "pronoun_subject":    "Pronoun / Subject Detector\n(he, she, they, i …)",
        "adjective_detector": "Adjective Detector\n(big, happy, old …)",
        "protagonist_intro":  "Protagonist Introduction Detector\n(once, one, there, a …)",
    }
    category_sets = {
        "pronoun_subject":    SUBJECT_PRONOUNS,
        "adjective_detector": ADJECTIVES,
        "protagonist_intro":  INTRO_SIGNALS,
    }

    for ax, (cat_name, info) in zip(axes, specialists.items()):
        plot_neuron_activation_bar(
            info["neuron"], info["top_tokens"],
            category_sets[cat_name],
            titles.get(cat_name, cat_name),
            ax=ax,
        )
        status = "✓ FOUND" if info["passed"] else "✗ WEAK"
        ax.set_title(f"{status} — Neuron {info['neuron']}\n"
                     f"{titles.get(cat_name, cat_name)}\n"
                     f"purity = {info['score']:.2f}",
                     fontsize=10)

    fig.suptitle("Specialist MLP Neurons (Li et al. methodology)", fontsize=14, y=1.01)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    plt.show()


def plot_neuron_activation_heatmap(activations: torch.Tensor,
                                   tokens: list[str],
                                   neuron_indices: list[int],
                                   max_tokens: int = 80,
                                   save_path: str = None):
    """
    Heatmap of selected neuron activations over the first `max_tokens` tokens.
    Rows = neurons, columns = tokens.
    """
    act_np = activations[:max_tokens, neuron_indices].numpy().T  # (n_sel, max_tokens)
    clean  = [t.replace("Ġ", "").replace("▁", "") for t in tokens[:max_tokens]]

    fig, ax = plt.subplots(figsize=(max(14, max_tokens * 0.18), len(neuron_indices) + 1))
    sns.heatmap(
        act_np, ax=ax, cmap="RdYlBu_r",
        xticklabels=clean, yticklabels=[f"N{n}" for n in neuron_indices],
        linewidths=0.3, linecolor="#eee",
        center=0,
    )
    ax.set_title("MLP Neuron Activations over Token Sequence\n"
                 "(specialist neurons highlighted)", fontsize=11)
    ax.tick_params(axis="x", rotation=90, labelsize=6)
    ax.tick_params(axis="y", rotation=0,  labelsize=8)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    plt.show()


def plot_activation_distribution(activations: torch.Tensor,
                                  specialist_indices: list[int],
                                  save_path: str = None):
    """Histogram of activation values for specialist neurons vs. a random baseline."""
    rng       = np.random.default_rng(42)
    all_idxs  = list(range(activations.shape[1]))
    other_idxs = [i for i in all_idxs if i not in specialist_indices]
    sample     = rng.choice(other_idxs,
                            size=min(10, len(other_idxs)),
                            replace=False).tolist()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Specialist neurons
    for n_idx in specialist_indices:
        acts = activations[:, n_idx].numpy()
        axes[0].hist(acts, bins=40, alpha=0.6, label=f"Neuron {n_idx}")
    axes[0].set_title("Activation distribution\n(Specialist neurons)", fontsize=10)
    axes[0].set_xlabel("Activation value"); axes[0].set_ylabel("Count")
    axes[0].legend(fontsize=8)

    # Random sample baseline
    for n_idx in sample:
        acts = activations[:, n_idx].numpy()
        axes[1].hist(acts, bins=40, alpha=0.4, color="grey")
    axes[1].set_title("Activation distribution\n(10 random baseline neurons)", fontsize=10)
    axes[1].set_xlabel("Activation value"); axes[1].set_ylabel("Count")

    plt.suptitle("Distribution Comparison: Specialist vs. Baseline Neurons", fontsize=12)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    plt.show()


# ── Summary report ─────────────────────────────────────────────────────────────

def save_mlp_report(specialists: dict, top_tokens_per_neuron: dict,
                    n_tokens: int, d_mlp: int, save_path: str):
    report = {
        "total_tokens_processed": n_tokens,
        "mlp_intermediate_dim":   d_mlp,
        "specialist_neurons": {
            cat: {
                "neuron_index":    info["neuron"],
                "category_purity": round(info["score"], 4),
                "found":           info["passed"],
                "top_tokens":      info["top_tokens"],
            }
            for cat, info in specialists.items()
        },
    }
    with open(save_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Report saved: {save_path}")
    return report


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    out = Path(OUTPUT_DIR) / "mlp_neurons"
    out.mkdir(parents=True, exist_ok=True)

    # 1. Load model
    print("Loading model …")
    model, tokenizer = load_model_and_tokenizer()

    # 2. Load stories
    stories = load_stories(n=N_STORIES)

    # 3. Collect MLP activations
    recorder = ActivationRecorder(model)
    activations, all_tokens = collect_activations(
        model, tokenizer, stories, recorder
    )

    # 4. Top-k tokens per neuron (Li et al.)
    print("\n── Computing top activating tokens per neuron …")
    top_tokens_per_neuron = get_top_tokens_per_neuron(
        activations, all_tokens, top_k=TOP_K_TOKENS
    )

    # 5. Classify specialist neurons
    print("\n── Classifying specialist neurons ─────────────────────────────────")
    specialists = classify_specialist_neurons(
        top_tokens_per_neuron, top_k=10, threshold=0.35
    )

    # 6. Plots
    print("\n── Generating plots …")
    plot_all_specialist_neurons(
        specialists,
        save_path=str(out / "specialist_neurons_combined.png"),
    )

    specialist_indices = [v["neuron"] for v in specialists.values()]
    plot_neuron_activation_heatmap(
        activations, all_tokens, specialist_indices, max_tokens=80,
        save_path=str(out / "neuron_activation_heatmap.png"),
    )
    plot_activation_distribution(
        activations, specialist_indices,
        save_path=str(out / "activation_distributions.png"),
    )

    # Individual neuron plots
    cat_sets = {
        "pronoun_subject":    SUBJECT_PRONOUNS,
        "adjective_detector": ADJECTIVES,
        "protagonist_intro":  INTRO_SIGNALS,
    }
    for cat_name, info in specialists.items():
        plot_neuron_activation_bar(
            info["neuron"], info["top_tokens"],
            cat_sets[cat_name],
            cat_name,
            save_path=str(out / f"neuron_{info['neuron']}_{cat_name}.png"),
        )

    # 7. Save report
    report = save_mlp_report(
        specialists, top_tokens_per_neuron,
        n_tokens=activations.shape[0],
        d_mlp=activations.shape[1],
        save_path=str(out / "mlp_report.json"),
    )

    # 8. Final summary
    print("\n── Phase 1 Complete ────────────────────────────────────────────────")
    for cat, info in report["specialist_neurons"].items():
        status = "✓ FOUND" if info["found"] else "✗ WEAK (lower threshold?)"
        print(f"  {status}  [{cat}] → neuron {info['neuron']} "
              f"(purity={info['category_purity']})")
    print("\nAll outputs saved to:", out)
    print("Ready for Phase 2: deeper models (2-layer, 8-layer).")
