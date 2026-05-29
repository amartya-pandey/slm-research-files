"""
Step 2: Replicating Attention Head Roles (Clark et al. / Voita et al. methodology)
─────────────────────────────────────────────────────────────────────────────────
Classifies all 16 heads of the 1-layer TinyStories model into:
  • Distance-based  → predict local grammar tokens (the / a / and / commas)
  • Semantic-based  → track long-range entities (banana, park, character names)

Produces heatmaps matching Figure 5 in Section 5 of the TinyStories paper.
"""

import os
import json
import torch
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
from step1_setup import (
    load_model_and_tokenizer,
    tokenize_paragraph,
    forward_pass,
    TEST_PARAGRAPH,
    OUTPUT_DIR,
)

matplotlib.rcParams.update({"font.family": "monospace", "font.size": 8})

# ── Helpers ────────────────────────────────────────────────────────────────────

def extract_attention_matrices(model, tokenizer, text: str):
    """Return (attentions, tokens) for a single paragraph."""
    inputs, tokens = tokenize_paragraph(text, tokenizer, verbose=False)
    outputs = forward_pass(model, inputs)
    # attentions[0]: shape (1, n_heads, seq_len, seq_len)
    attn = outputs.attentions[0].squeeze(0)   # → (n_heads, seq_len, seq_len)
    attn = attn.cpu().numpy()
    return attn, tokens


# ── Clark et al. (2019): distance-based scoring ───────────────────────────────

def compute_relative_distance_score(attn_matrix: np.ndarray, max_dist: int = 5) -> dict:
    """
    For every head, compute the fraction of attention mass concentrated at each
    relative distance offset d ∈ {-max_dist, …, +max_dist}.

    Returns: { head_idx: { distance: mean_attention_fraction } }

    Interpretation (Clark et al.):
      A "positional / distance head" shows a sharp spike at one fixed offset.
    """
    n_heads, seq_len, _ = attn_matrix.shape
    results = {}
    for h in range(n_heads):
        dist_scores = {}
        for d in range(-max_dist, max_dist + 1):
            total = 0.0
            count = 0
            for i in range(seq_len):
                j = i + d
                if 0 <= j < seq_len:
                    total += attn_matrix[h, i, j]
                    count += 1
            dist_scores[d] = total / count if count > 0 else 0.0
        results[h] = dist_scores
    return results


def classify_distance_heads(dist_scores: dict, threshold: float = 0.30) -> list[int]:
    """
    Label a head as "distance-based" if > `threshold` of its total attention
    mass is concentrated at a single relative offset.
    """
    distance_heads = []
    for h, scores in dist_scores.items():
        peak = max(scores.values())
        if peak >= threshold:
            distance_heads.append(h)
    return distance_heads


# ── Voita et al. (2019): positional / syntactic / semantic classification ──────

# Token categories used throughout the paper
GRAMMAR_TOKENS  = {"the", "a", "an", "and", "but", "or", ",", ".", "'s", "of", "in", "to"}
ENTITY_TOKENS   = {"banana", "park", "tree", "tom", "lucy", "he", "she", "they", "it"}
CHARACTER_NAMES = {"tom", "lucy"}
ARTICLE_TOKENS  = {"the", "a", "an"}


def voita_head_type(attn_row: np.ndarray, src_token: str,
                    tokens_lower: list[str]) -> str:
    """
    Classify one (src_token, attention_row) pair via Voita et al.'s rules:
      - 'positional' : peak at fixed offset (distance head)
      - 'syntactic'  : attends to dependency-related grammar tokens
      - 'semantic'   : attends to content / entity tokens

    (This is a lightweight re-implementation without a full dependency parser.)
    """
    peak_idx  = int(np.argmax(attn_row))
    peak_tok  = tokens_lower[peak_idx] if peak_idx < len(tokens_lower) else ""

    if peak_tok in ENTITY_TOKENS:
        return "semantic"
    if peak_tok in GRAMMAR_TOKENS:
        return "syntactic"
    return "positional"


# ── Semantic pattern finders ───────────────────────────────────────────────────

def find_semantic_patterns(attn: np.ndarray, tokens: list[str]) -> dict:
    """
    Search all 16 heads for the three semantic patterns described in the paper:
      1. Articles ("the" / "a") → "banana"
      2. Articles               → "park"
      3. Character name tracking ("tom" / "lucy")

    Returns a dict keyed by pattern name, mapping to the best matching head index
    and a per-head score.
    """
    tokens_lower = [t.lower().strip("Ġ▁") for t in tokens]  # remove BPE prefix chars

    def token_indices(target_set: set[str]) -> list[int]:
        return [i for i, t in enumerate(tokens_lower) if t in target_set]

    article_idxs   = token_indices(ARTICLE_TOKENS)
    banana_idxs    = token_indices({"banana"})
    park_idxs      = token_indices({"park"})
    char_idxs      = token_indices(CHARACTER_NAMES)

    patterns: dict[str, dict] = {
        "articles_to_banana":   {"target_src": article_idxs, "target_dst": banana_idxs},
        "articles_to_park":     {"target_src": article_idxs, "target_dst": park_idxs},
        "character_tracking":   {"target_src": char_idxs,    "target_dst": char_idxs},
    }

    results = {}
    for pattern_name, cfg in patterns.items():
        src_idxs = cfg["target_src"]
        dst_idxs = cfg["target_dst"]
        if not src_idxs or not dst_idxs:
            print(f"  Warning: missing tokens for pattern '{pattern_name}'; skipping.")
            continue

        head_scores = []
        for h in range(attn.shape[0]):
            # Mean attention from every source index to every destination index
            score = float(np.mean([
                attn[h, s, d]
                for s in src_idxs
                for d in dst_idxs
                if s != d   # ignore self-attention
            ])) if src_idxs and dst_idxs else 0.0
            head_scores.append(score)

        best_head = int(np.argmax(head_scores))
        results[pattern_name] = {
            "best_head":   best_head,
            "head_scores": head_scores,
            "src_indices": src_idxs,
            "dst_indices": dst_idxs,
        }
        print(f"  Pattern '{pattern_name}': best head = {best_head} "
              f"(score = {head_scores[best_head]:.4f})")

    return results


# ── Visualisation ──────────────────────────────────────────────────────────────

def plot_single_head(ax, attn_matrix: np.ndarray, tokens: list[str],
                     head_idx: int, title: str,
                     highlight_src: list[int] = None,
                     highlight_dst: list[int] = None):
    """Draw a single attention heatmap on `ax`."""
    mat = attn_matrix[head_idx]
    clean_tokens = [t.replace("Ġ", " ").replace("▁", " ").strip() for t in tokens]

    sns.heatmap(
        mat,
        ax=ax,
        cmap="Blues",
        vmin=0, vmax=mat.max(),
        xticklabels=clean_tokens,
        yticklabels=clean_tokens,
        linewidths=0.3,
        linecolor="lightgrey",
        cbar=True,
        cbar_kws={"shrink": 0.6},
    )
    ax.set_title(title, fontsize=9, pad=6)
    ax.tick_params(axis="x", rotation=90, labelsize=6)
    ax.tick_params(axis="y", rotation=0,  labelsize=6)

    # Highlight source rows and destination columns
    for i in (highlight_src or []):
        ax.add_patch(plt.Rectangle((0, i), mat.shape[1], 1,
                                   fill=False, edgecolor="green", lw=1.5))
    for j in (highlight_dst or []):
        ax.add_patch(plt.Rectangle((j, 0), 1, mat.shape[0],
                                   fill=False, edgecolor="red", lw=1.5))


def plot_all_heads_grid(attn: np.ndarray, tokens: list[str],
                        distance_heads: list[int],
                        semantic_patterns: dict,
                        save_path: str = None):
    """4×4 grid overview of all 16 heads with distance/semantic labels."""
    n_heads = attn.shape[0]
    fig, axes = plt.subplots(4, 4, figsize=(28, 28))
    fig.suptitle("TinyStories-1Layer: All 16 Attention Heads\n"
                 "(green border = distance-based, red border = semantic)",
                 fontsize=14, y=1.01)

    semantic_head_ids = {v["best_head"] for v in semantic_patterns.values()}

    for h in range(n_heads):
        ax  = axes[h // 4][h % 4]
        mat = attn[h]
        clean = [t.replace("Ġ", " ").replace("▁", " ").strip() for t in tokens]
        sns.heatmap(mat, ax=ax, cmap="Blues", vmin=0, vmax=mat.max(),
                    xticklabels=clean, yticklabels=clean,
                    linewidths=0.2, linecolor="#ddd",
                    cbar=False)
        ax.tick_params(labelsize=4, rotation=90)
        ax.set_title(f"Head {h}", fontsize=8)

        # Coloured border
        for spine in ax.spines.values():
            if h in distance_heads and h not in semantic_head_ids:
                spine.set_edgecolor("green"); spine.set_linewidth(2.5)
            elif h in semantic_head_ids:
                spine.set_edgecolor("red");   spine.set_linewidth(2.5)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    plt.show()


def plot_distance_profiles(dist_scores: dict, distance_heads: list[int],
                           save_path: str = None):
    """Bar-chart of attention mass by relative distance for each distance head."""
    n = len(distance_heads)
    if n == 0:
        print("No distance heads found.")
        return

    cols = min(4, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    axes = np.array(axes).flatten() if n > 1 else [axes]

    fig.suptitle("Distance Head Profiles (Clark et al. methodology)", fontsize=13)

    for idx, h in enumerate(distance_heads):
        scores = dist_scores[h]
        dists  = sorted(scores.keys())
        vals   = [scores[d] for d in dists]
        axes[idx].bar(dists, vals, color="steelblue", edgecolor="white")
        axes[idx].set_title(f"Head {h}", fontsize=10)
        axes[idx].set_xlabel("Relative distance (tokens)")
        axes[idx].set_ylabel("Mean attention mass")
        axes[idx].axhline(0, color="k", linewidth=0.5)

    for j in range(idx + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    plt.show()


def plot_semantic_head_details(attn: np.ndarray, tokens: list[str],
                               semantic_patterns: dict,
                               save_path: str = None):
    """One heatmap per semantic pattern with highlighted src/dst tokens."""
    n = len(semantic_patterns)
    if n == 0:
        print("No semantic patterns to plot.")
        return

    fig, axes = plt.subplots(1, n, figsize=(10 * n, 10))
    if n == 1:
        axes = [axes]

    pattern_labels = {
        "articles_to_banana":  "Articles → Banana\n(entity tracking)",
        "articles_to_park":    "Articles → Park\n(location tracking)",
        "character_tracking":  "Character Name Tracking\n(Tom / Lucy)",
    }

    for ax, (pattern_name, info) in zip(axes, semantic_patterns.items()):
        h   = info["best_head"]
        src = info["src_indices"]
        dst = info["dst_indices"]
        label = pattern_labels.get(pattern_name, pattern_name)
        plot_single_head(ax, attn, tokens, h,
                         title=f"Head {h}: {label}",
                         highlight_src=src, highlight_dst=dst)

    fig.suptitle("Semantic Attention Heads (Voita et al. classification)",
                 fontsize=14, y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    plt.show()


def plot_grammar_token_attention(attn: np.ndarray, tokens: list[str],
                                 distance_heads: list[int],
                                 save_path: str = None):
    """
    For each distance head, show which tokens receive the most attention from
    grammar-position tokens ("the", "a", "and", commas), replicating the
    paper's finding that these heads predict local grammar.
    """
    tokens_lower = [t.lower().strip("Ġ▁") for t in tokens]
    grammar_idxs = [i for i, t in enumerate(tokens_lower)
                    if t in GRAMMAR_TOKENS]

    if not grammar_idxs:
        print("No grammar tokens found in the test paragraph.")
        return

    n = len(distance_heads)
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    axes = np.array(axes).flatten() if n > 1 else [axes]

    clean = [t.replace("Ġ", " ").replace("▁", " ").strip() for t in tokens]

    for idx, h in enumerate(distance_heads):
        # Average attention FROM grammar-token positions
        avg_attn = attn[h][grammar_idxs, :].mean(axis=0)
        axes[idx].bar(range(len(clean)), avg_attn, color="coral", edgecolor="white")
        axes[idx].set_xticks(range(len(clean)))
        axes[idx].set_xticklabels(clean, rotation=90, fontsize=6)
        axes[idx].set_title(f"Head {h}: Grammar-token attention destinations",
                            fontsize=9)
        axes[idx].set_ylabel("Mean attention weight")

    for j in range(idx + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Where do grammar positions attend? (Distance heads)", fontsize=13)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    plt.show()


# ── Summary report ─────────────────────────────────────────────────────────────

def save_head_classification_report(distance_heads, semantic_patterns,
                                    tokens, dist_scores, save_path: str):
    tokens_lower = [t.lower().strip("Ġ▁") for t in tokens]
    report = {
        "distance_based_heads": distance_heads,
        "distance_head_profiles": {
            str(h): dist_scores[h] for h in distance_heads
        },
        "semantic_heads": {
            k: {
                "best_head":   v["best_head"],
                "score":       v["head_scores"][v["best_head"]],
                "src_tokens":  [tokens_lower[i] for i in v["src_indices"]
                                if i < len(tokens_lower)],
                "dst_tokens":  [tokens_lower[i] for i in v["dst_indices"]
                                if i < len(tokens_lower)],
            }
            for k, v in semantic_patterns.items()
        },
    }
    with open(save_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Report saved: {save_path}")
    return report


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    out = Path(OUTPUT_DIR) / "attention"
    out.mkdir(parents=True, exist_ok=True)

    print("Loading model …")
    model, tokenizer = load_model_and_tokenizer()

    print(f"\nExtracting attention matrices for test paragraph …")
    attn, tokens = extract_attention_matrices(model, tokenizer, TEST_PARAGRAPH)
    print(f"  Attention shape: {attn.shape}  ({attn.shape[0]} heads, "
          f"{attn.shape[1]} tokens × {attn.shape[2]} tokens)")
    print(f"  Tokens: {tokens}")

    # ── Distance-based analysis (Clark et al.) ─────────────────────────────────
    print("\n── Distance-based analysis (Clark et al.) ──────────────────────────")
    dist_scores     = compute_relative_distance_score(attn, max_dist=5)
    distance_heads  = classify_distance_heads(dist_scores, threshold=0.30)
    print(f"  Distance-based heads (threshold=0.30): {distance_heads}")

    # ── Semantic-pattern analysis (Voita et al.) ───────────────────────────────
    print("\n── Semantic pattern analysis (Voita et al.) ────────────────────────")
    semantic_patterns = find_semantic_patterns(attn, tokens)

    # ── Plots ──────────────────────────────────────────────────────────────────
    print("\n── Generating plots …")
    plot_all_heads_grid(
        attn, tokens, distance_heads, semantic_patterns,
        save_path=str(out / "all_heads_grid.png"),
    )
    plot_distance_profiles(
        dist_scores, distance_heads,
        save_path=str(out / "distance_head_profiles.png"),
    )
    plot_semantic_head_details(
        attn, tokens, semantic_patterns,
        save_path=str(out / "semantic_head_details.png"),
    )
    plot_grammar_token_attention(
        attn, tokens, distance_heads,
        save_path=str(out / "grammar_token_destinations.png"),
    )

    # ── Report ─────────────────────────────────────────────────────────────────
    report = save_head_classification_report(
        distance_heads, semantic_patterns, tokens, dist_scores,
        save_path=str(out / "head_classification_report.json"),
    )

    print("\n── Summary ─────────────────────────────────────────────────────────")
    print(f"  Distance-based heads : {report['distance_based_heads']}")
    for name, info in report["semantic_heads"].items():
        print(f"  Semantic '{name}': head {info['best_head']}  "
              f"(src={info['src_tokens']}, dst={info['dst_tokens']})")

    print("\nStep 2 complete. Proceed to step3_mlp_neurons.py")
