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
