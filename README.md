# Autoresearch: Titanic Survival Prediction

An implementation of the [Karpathy autoresearch](https://github.com/karpathy/autoresearch) pattern applied to a classic ML classification problem instead of LLM training.

The idea: point an AI coding agent at `train.py` with instructions in `program.md`, and let it autonomously experiment with different approaches, features, and hyperparameters. The agent modifies code, runs the experiment, checks if the result improved, keeps or discards, and repeats.

**You sleep. The agent runs experiments.**

## How It Works

```
program.md (you write this - instructions for the AI agent)
    → AI agent reads train.py
    → Proposes an experiment (new feature, different model, hyperparameter change)
    → Modifies train.py
    → Runs: python train.py
    → Checks val_auc in output
    → If improved: git commit (keep)
    → If not: git reset (discard)
    → Logs result to results.tsv
    → Repeats
```

## Files

| File | Who Modifies | Purpose |
|---|---|---|
| `prepare.py` | Nobody (read-only) | Downloads Titanic data, creates train/val/test splits, provides evaluation utilities |
| `train.py` | The AI agent | Model code. This is what the agent experiments with. |
| `program.md` | You (the human) | Instructions for the AI agent. You're "programming the researcher." |
| `results.tsv` | Auto-generated | Log of every experiment (kept, discarded, or crashed) |
| `analyze.py` | Nobody (utility) | Visualize experiment results from results.tsv |

## Setup

```bash
# Create environment
uv init && uv add pandas scikit-learn xgboost lightgbm

# Prepare data (run once)
uv run python prepare.py

# Run a single experiment manually (to verify setup)
uv run python train.py

# Then point your AI agent at program.md and let it run
```

## Running with OpenCode

```bash
opencode --skill program.md
# Or simply open the repo and tell the agent: "Read program.md and follow the instructions"
```

## Experiment Results

10 autonomous experiments. 5 kept. 4 discarded. 1 crash. **AUC improved from 0.8890 to 0.9485 (+6.7%).**

| # | Hypothesis | Model | AUC | Features | Status |
|---|---|---|---|---|---|
| 0 | *Baseline* | LogisticRegression | 0.8890 | 9 | Starting point |
| 1 | Extract title from Name (Mr, Mrs, Miss, Master) | LogisticRegression | 0.9159 | 13 | **KEPT** (+0.027) |
| 2 | Add family_size and is_alone | LogisticRegression | 0.9155 | 15 | DISCARDED |
| 3 | Switch to RandomForest (300 trees, depth 6) | RandomForest | 0.9258 | 13 | **KEPT** (+0.010) |
| 4 | Group-based age imputation (Pclass+Sex median) | RandomForest | 0.9223 | 13 | DISCARDED |
| 5 | Switch to XGBoost | XGBClassifier | - | - | CRASH (libomp) |
| 6 | Switch to GradientBoosting (200 trees, depth 3) | GradientBoosting | 0.9438 | 13 | **KEPT** (+0.018) |
| 7 | Add log-transformed fare | GradientBoosting | 0.9450 | 14 | **KEPT** (+0.001) |
| 8 | Add sex*pclass interaction feature | GradientBoosting | 0.9485 | 15 | **KEPT** (+0.004) |
| 9 | Tune hyperparams (500 trees, lr=0.05) | GradientBoosting | 0.9359 | 15 | DISCARDED |
| 10 | Voting ensemble (GB+RF+LR soft voting) | VotingClassifier | 0.9483 | 15 | DISCARDED |

### Charts

**AUC across all experiments:**

![AUC Progression](charts/01_auc_progression.png)

**Cumulative improvement (kept experiments only):**

![Cumulative Improvement](charts/02_cumulative_improvement.png)

**Summary dashboard:**

![Experiment Summary](charts/03_experiment_summary.png)

### Key Takeaways

- **Feature engineering had the single biggest impact.** Title extraction alone jumped AUC by +0.027. The sex*pclass interaction added another +0.004 on top of a strong model.
- **Model selection mattered.** GradientBoosting outperformed both LogisticRegression and RandomForest on this dataset.
- **Not every experiment improves things.** 4 out of 10 were discarded, 1 crashed. That's normal. The autoresearch pattern's value is that it tries things cheaply and only keeps what works.
- **Ensembles didn't help here.** The VotingClassifier scored marginally below the single GradientBoosting model while adding complexity. Simpler won.
- **Hyperparameter tuning can go backwards.** Experiment 9 (more trees, lower learning rate) actually hurt performance on this small dataset.

## Key Design Decisions

- **Fixed evaluation**: `prepare.py` defines the train/val/test split and the evaluation function. The agent can't change how it's measured.
- **Single metric**: `val_auc` (validation AUC-ROC). Simple, clear, comparable across any approach.
- **Time budget**: Each experiment should complete in under 60 seconds. This isn't deep learning - it's tabular ML.
- **Git as experiment tracker**: Each kept improvement is a commit. Discarded experiments are reverted. The git log IS the experiment history.

## Adapting This Pattern

Replace Titanic with your own problem:
1. Modify `prepare.py` to load your data and define your evaluation metric
2. Modify `train.py` with a baseline model for your problem
3. Update `program.md` with domain-specific experiment ideas
4. Let the agent run
