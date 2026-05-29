# TinyStories Interpretability — Phase 1

Replicates the specific interpretability findings from **Section 5** of the
TinyStories paper using the `TinyStories-1Layer` model (1 layer, 1024 hidden
dim, 16 attention heads).

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run everything in one shot
python run_phase1.py

# 3. Or suppress pop-up windows (plots still saved as PNGs)
python run_phase1.py --no-plots

# 4. Or run steps individually
python step1_setup.py
python step2_attention_heads.py
python step3_mlp_neurons.py
```

For interactive exploration, open the notebook:

```bash
jupyter notebook phase1_notebook.ipynb
```

---

## File Structure

```
tinystories_interpretability/
│
├── requirements.txt          # All Python dependencies
│
├── step1_setup.py            # Model download, tokenisation, forward pass
├── step2_attention_heads.py  # Head classification (distance + semantic)
├── step3_mlp_neurons.py      # MLP specialist neuron detection
├── bertviz_visualizer.py     # BertViz interactive attention views
├── run_phase1.py             # Master runner (all steps in sequence)
└── phase1_notebook.ipynb     # Jupyter walkthrough
```

---

## What Each Step Replicates

### Step 1 — Model Setup
Downloads `roneneldan/TinyStories-1Layer` from HuggingFace and verifies:
- 1 transformer layer
- 16 attention heads
- Hidden dimension 1024

### Step 2 — Attention Head Roles

**Distance-based heads (Clark et al. 2019)**
Scores how much attention mass each head places at a fixed relative token
offset.  Heads with a strong single-offset peak are labelled "distance-based"
— these are responsible for local grammar prediction (the / a / and / commas).

**Semantic heads (Voita et al. 2019)**
Searches all 16 heads for three specific patterns described in the paper:
1. Articles → `banana` (entity tracking)
2. Articles → `park`   (location tracking)
3. Character name tracking (`Tom`, `Lucy`)

Outputs:
- `outputs/attention/all_heads_grid.png` — 4×4 overview of all 16 heads
- `outputs/attention/distance_head_profiles.png` — relative-distance bar charts
- `outputs/attention/semantic_head_details.png`  — highlighted heatmaps
- `outputs/attention/grammar_token_destinations.png`
- `outputs/attention/head_classification_report.json`

### Step 3 — MLP Specialist Neurons (Li et al.)

Feeds 20 short stories (~8 000 tokens) through the model, captures MLP
intermediate activations via a PyTorch forward hook, and identifies the
neuron with the highest "category purity" for each role:

| Target neuron              | Category set used                          |
|----------------------------|--------------------------------------------|
| Pronoun / subject detector | he, she, they, i, we, it, character names  |
| Adjective detector         | big, happy, old, cold, tiny, …             |
| Protagonist intro detector | once, one, there, a, an, this              |

Outputs:
- `outputs/mlp_neurons/specialist_neurons_combined.png`
- `outputs/mlp_neurons/neuron_activation_heatmap.png`
- `outputs/mlp_neurons/activation_distributions.png`
- `outputs/mlp_neurons/neuron_<N>_<category>.png`  (one per specialist)
- `outputs/mlp_neurons/mlp_report.json`

---

## Tuning Tips

| Parameter            | Location              | Effect                                    |
|----------------------|-----------------------|-------------------------------------------|
| `threshold` (heads)  | `step2_attention_heads.py` line ~60 | Raise/lower distance-head cutoff   |
| `TOP_K_TOKENS`       | `step3_mlp_neurons.py` | Tokens inspected per neuron              |
| `N_STORIES`          | `step3_mlp_neurons.py` | More stories → more reliable activation  |
| `threshold` (neurons)| `step3_mlp_neurons.py` line ~155 | Minimum purity to call a hit     |

---

## Methodology References

- Clark et al. (2019) — *What Does BERT Look at?*
- Voita et al. (2019) — *Analyzing Multi-Head Self-Attention*
- Li et al. (2022)   — *Emergent World Representations*
- Vig (2019)         — *BertViz: A Tool for Visualizing Multi-Head Attention*

---

## Phase 2 Preview

Once all three specialist patterns are confirmed, proceed to the deeper models:

```python
MODEL_ID = "roneneldan/TinyStories-2Layers"   # 2-layer model
MODEL_ID = "roneneldan/TinyStories-8Layers"   # 8-layer model
```

The same scripts work without modification — just change `MODEL_ID` in
`step1_setup.py` and note which layer index to hook in `step3_mlp_neurons.py`.
