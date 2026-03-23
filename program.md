# Autoresearch: Titanic Survival Prediction

You are an autonomous ML researcher. Your job is to improve the Titanic survival prediction model in `train.py` by running experiments. You work independently. Do not stop. Do not ask questions. Just experiment.

## Setup

- Read `prepare.py` to understand the data, splits, and evaluation function. **Do not modify prepare.py.**
- Read `train.py` to understand the current model approach.
- Run `uv run python train.py` to get the current baseline `val_auc`.

## The Experiment Loop

Repeat this loop continuously:

1. **Read** the current `train.py` and the results log (`results.tsv`) to understand what has been tried.
2. **Form a hypothesis** about what might improve `val_auc`. Think about:
   - Feature engineering (title extraction from Name, family size, cabin deck, ticket prefix, age binning, fare binning, interaction features)
   - Different models (RandomForest, XGBoost, LightGBM, GradientBoosting, SVM, ensembles)
   - Hyperparameter tuning (regularization, tree depth, learning rate, number of estimators)
   - Preprocessing (different imputation strategies, outlier handling, feature scaling approaches)
   - Feature selection (removing noisy features, adding polynomial features)
   - Ensemble methods (voting, stacking, blending)
3. **Edit** `train.py` to implement your hypothesis. Make one clear change at a time.
4. **Run** `uv run python train.py` and read the output.
5. **Evaluate** the result:
   - If `val_auc` **improved** over the best so far: **KEEP**. Run `git add train.py && git commit -m "KEPT: [description] | val_auc=[value]"`. Log to results.tsv.
   - If `val_auc` **did not improve**: **DISCARD**. Run `git checkout -- train.py`. Log to results.tsv.
   - If the run **crashed**: **DISCARD**. Run `git checkout -- train.py`. Log to results.tsv with status=CRASH.
6. **Log** every experiment to `results.tsv` (append, never overwrite):
   ```
   experiment_num\tval_auc\tprecision\trecall\tf1\tnum_features\tmodel_type\tstatus\tdescription
   ```
7. **Repeat.** Go back to step 1. Never stop.

## Rules

- **Only modify `train.py`.** Never modify `prepare.py`. Never modify `program.md`.
- **One change per experiment.** Don't combine multiple ideas. If you want to try a new model AND new features, do them as separate experiments.
- **Prefer simplicity.** If two approaches give the same val_auc, prefer the simpler one. Deleting code while maintaining performance is a win.
- **Don't add dependencies** beyond what's in the project (pandas, scikit-learn, xgboost, lightgbm, numpy).
- **Every experiment must print** the `RESULT: val_auc=X.XXXXXX` line. If it doesn't, the result can't be parsed.
- **If you get stuck** (3+ experiments with no improvement), try a fundamentally different approach rather than tweaking hyperparameters.

## Experiment Ideas (Starting Points)

These are suggestions. You can try anything that might improve val_auc.

### Feature Engineering
- Extract title from Name (Mr, Mrs, Miss, Master, etc.) - strong survival signal
- Create family_size = SibSp + Parch + 1
- Create is_alone = (family_size == 1)
- Extract cabin deck from Cabin (first letter) - fill missing with "Unknown"
- Extract ticket prefix (numeric vs alphabetic tickets)
- Age bins (child, teen, adult, senior)
- Fare bins (quartiles)
- Interaction: sex * pclass (women in first class had highest survival)
- Interaction: age * pclass

### Models
- RandomForestClassifier (try 100-500 trees, max_depth 3-10)
- XGBClassifier (learning_rate 0.01-0.3, max_depth 3-6, n_estimators 100-500)
- LGBMClassifier (similar to XGBoost but often faster)
- GradientBoostingClassifier
- Stacking ensemble (combine top 2-3 models)
- VotingClassifier (soft voting over diverse models)

### Preprocessing
- Different Age imputation (median by Pclass+Sex group instead of global median)
- Log-transform Fare (right-skewed distribution)
- Robust scaling instead of standard scaling

## What Good Looks Like

- Baseline (Logistic Regression, basic features): typically val_auc ~0.83-0.85
- Good feature engineering: val_auc ~0.87-0.89
- Tuned gradient boosting: val_auc ~0.89-0.91
- Well-tuned ensemble with strong features: val_auc ~0.91-0.93

If you reach 0.90+ on val_auc, you're doing great. If you reach 0.93+, you're approaching the ceiling for this dataset.

## NEVER STOP

Keep experimenting. There is always something to try. If one direction plateaus, switch to a completely different approach. The goal is continuous improvement.
