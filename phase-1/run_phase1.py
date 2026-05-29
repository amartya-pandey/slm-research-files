"""
run_phase1.py — Master runner for Phase 1: Setup and Baseline Replication
──────────────────────────────────────────────────────────────────────────
Runs all three steps in sequence with a clean printed summary at the end.

Usage:
    python run_phase1.py [--no-plots] [--stories N]

Flags:
    --no-plots    Skip matplotlib display (still saves PNGs to outputs/)
    --stories N   Override the number of stories to process (default: 20)
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="TinyStories Phase 1 runner")
    p.add_argument("--no-plots", action="store_true",
                   help="Suppress matplotlib pop-up windows (PNGs still saved)")
    p.add_argument("--stories",  type=int, default=20,
                   help="Number of TinyStories to process in Step 3 (default: 20)")
    return p.parse_args()


# ── Step orchestration ────────────────────────────────────────────────────────

def run_step1(model, tokenizer):
    from step1_setup import (
        inspect_architecture, tokenize_paragraph,
        forward_pass, TEST_PARAGRAPH,
    )
    print("\n" + "═" * 65)
    print("STEP 1 — Model Setup and Verification")
    print("═" * 65)
    inspect_architecture(model, tokenizer)
    inputs, tokens = tokenize_paragraph(TEST_PARAGRAPH, tokenizer, verbose=True)
    outputs = forward_pass(model, inputs)
    print(f"Attention shape : {outputs.attentions[0].shape}")
    print(f"Hidden states   : {len(outputs.hidden_states)} snapshots")
    return inputs, tokens, outputs


def run_step2(model, tokenizer, show_plots: bool = True):
    from step2_attention_heads import (
        extract_attention_matrices,
        compute_relative_distance_score,
        classify_distance_heads,
        find_semantic_patterns,
        plot_all_heads_grid,
        plot_distance_profiles,
        plot_semantic_head_details,
        plot_grammar_token_attention,
        save_head_classification_report,
        TEST_PARAGRAPH, OUTPUT_DIR,
    )
    from pathlib import Path

    print("\n" + "═" * 65)
    print("STEP 2 — Attention Head Classification")
    print("═" * 65)

    out = Path(OUTPUT_DIR) / "attention"
    out.mkdir(parents=True, exist_ok=True)

    attn, tokens = extract_attention_matrices(model, tokenizer, TEST_PARAGRAPH)
    print(f"Attention tensor shape: {attn.shape}")

    dist_scores    = compute_relative_distance_score(attn, max_dist=5)
    distance_heads = classify_distance_heads(dist_scores, threshold=0.30)
    print(f"Distance-based heads  : {distance_heads}")

    semantic_patterns = find_semantic_patterns(attn, tokens)

    if show_plots:
        import matplotlib
        matplotlib.use("Agg")   # non-interactive backend; saves to disk
        plot_all_heads_grid(attn, tokens, distance_heads, semantic_patterns,
                            save_path=str(out / "all_heads_grid.png"))
        plot_distance_profiles(dist_scores, distance_heads,
                               save_path=str(out / "distance_head_profiles.png"))
        plot_semantic_head_details(attn, tokens, semantic_patterns,
                                   save_path=str(out / "semantic_head_details.png"))
        plot_grammar_token_attention(attn, tokens, distance_heads,
                                     save_path=str(out / "grammar_token_destinations.png"))

    report = save_head_classification_report(
        distance_heads, semantic_patterns, tokens, dist_scores,
        save_path=str(out / "head_classification_report.json"),
    )
    return report, attn, tokens


def run_step3(model, tokenizer, n_stories: int = 20, show_plots: bool = True):
    import step3_mlp_neurons as s3
    from pathlib import Path

    print("\n" + "═" * 65)
    print("STEP 3 — MLP Neuron Specialist Detection")
    print("═" * 65)

    out = Path(s3.OUTPUT_DIR) / "mlp_neurons"
    out.mkdir(parents=True, exist_ok=True)

    stories = s3.load_stories(n=n_stories)
    recorder = s3.ActivationRecorder(model)
    activations, all_tokens = s3.collect_activations(
        model, tokenizer, stories, recorder
    )
    top_tokens = s3.get_top_tokens_per_neuron(
        activations, all_tokens, top_k=s3.TOP_K_TOKENS
    )
    specialists = s3.classify_specialist_neurons(top_tokens, top_k=10, threshold=0.35)

    if show_plots:
        import matplotlib
        matplotlib.use("Agg")
        s3.plot_all_specialist_neurons(
            specialists,
            save_path=str(out / "specialist_neurons_combined.png"),
        )
        specialist_idxs = [v["neuron"] for v in specialists.values()]
        s3.plot_neuron_activation_heatmap(
            activations, all_tokens, specialist_idxs, max_tokens=80,
            save_path=str(out / "neuron_activation_heatmap.png"),
        )
        s3.plot_activation_distribution(
            activations, specialist_idxs,
            save_path=str(out / "activation_distributions.png"),
        )

    report = s3.save_mlp_report(
        specialists, top_tokens,
        n_tokens=activations.shape[0],
        d_mlp=activations.shape[1],
        save_path=str(out / "mlp_report.json"),
    )
    return report


# ── Summary printer ────────────────────────────────────────────────────────────

def print_final_summary(attn_report: dict, mlp_report: dict):
    print("\n" + "═" * 65)
    print("PHASE 1 COMPLETE — REPLICATION SUMMARY")
    print("═" * 65)

    print("\n[ Attention Heads ]")
    dist_heads = attn_report.get("distance_based_heads", [])
    print(f"  Distance-based heads found : {dist_heads}")
    for name, info in attn_report.get("semantic_heads", {}).items():
        print(f"  Semantic '{name}': head {info['best_head']}  "
              f"(score={info['score']:.4f}  "
              f"src={info['src_tokens']}  dst={info['dst_tokens']})")

    print("\n[ MLP Specialist Neurons ]")
    for cat, info in mlp_report.get("specialist_neurons", {}).items():
        status = "✓ FOUND" if info["found"] else "✗ WEAK"
        print(f"  {status}  [{cat}] → neuron {info['neuron_index']}  "
              f"(purity={info['category_purity']})")

    print("\nAll artefacts saved under ./outputs/")
    print("Next step → Phase 2: deeper TinyStories models (2-layer, 8-layer)\n")


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()
    show = not args.no_plots

    from step1_setup import load_model_and_tokenizer

    model, tokenizer = load_model_and_tokenizer()
    run_step1(model, tokenizer)
    attn_report, _, _ = run_step2(model, tokenizer, show_plots=show)
    mlp_report        = run_step3(model, tokenizer,
                                  n_stories=args.stories, show_plots=show)
    print_final_summary(attn_report, mlp_report)
