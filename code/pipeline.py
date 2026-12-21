"""Shared code for the ALDH1A3 experiments."""

import csv
import os
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, f1_score, matthews_corrcoef,
                             precision_score, recall_score)

from chemprop import data, featurizers
from chemprop.nn import BondMessagePassing, NormAggregation

RDLogger.DisableLog("rdApp.*")

ISOFORMS = ["aldh1a3", "aldh1a1", "aldh1a2", "aldh2", "aldh3a1"]
INPUT_COL = "smiles_std"
ACT_COLS = [f"{iso}_active" for iso in ISOFORMS]
SEL_COL = "aldh1a3_selective"
FILTER_COL = "sanitized"
TARGET = "aldh1a3"

DATA_PATH = os.environ.get("ALDH_DATA", "dataset/aldh_panel.csv")
RESULTS_DIR = Path(os.environ.get("ALDH_RESULTS", "results"))

EPOCHS = 40
PATIENCE = 5
LEARNING_RATE = 1e-3
BATCH_SIZE = 64
HIDDEN_DIM = 300
DEPTH = 3
N_FOLDS = 10
MARGIN = 1.0

STRATEGIES = ("masked", "inactive", "dropped")

GPU = 0  # which lab GPU to use
if torch.cuda.is_available():
    DEVICE = torch.device(f"cuda:{GPU}" if torch.cuda.device_count() > GPU else "cuda:0")
else:
    DEVICE = torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


# data

def murcko_scaffold(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)


def load_panel(path=DATA_PATH):
    df = pd.read_csv(path)
    needed = [INPUT_COL, SEL_COL, FILTER_COL] + ACT_COLS
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")

    df = df[df[FILTER_COL] == True].copy()  # noqa: E712
    df = df.dropna(subset=[INPUT_COL]).reset_index(drop=True)
    df["scaffold"] = df[INPUT_COL].apply(murcko_scaffold)
    df = df.dropna(subset=["scaffold"]).reset_index(drop=True)
    return df


def scaffold_kfold(df, n_folds=N_FOLDS, seed=0):
    groups = defaultdict(list)
    for i, scaffold in enumerate(df["scaffold"]):
        groups[scaffold].append(i)

    group_list = list(groups.values())
    random.Random(seed).shuffle(group_list)
    group_list.sort(key=len, reverse=True)

    folds = [[] for _ in range(n_folds)]
    for group in group_list:
        smallest = min(range(n_folds), key=lambda i: len(folds[i]))
        folds[smallest].extend(group)
    return folds


def fold_frames(df, folds, fold_i):
    n = len(folds)
    val_i = (fold_i + 1) % n
    train_idx = [i for j in range(n) if j not in (fold_i, val_i) for i in folds[j]]
    return (df.iloc[train_idx].reset_index(drop=True),
            df.iloc[folds[val_i]].reset_index(drop=True),
            df.iloc[folds[fold_i]].reset_index(drop=True))


def build_targets(sub_df, tasks=ISOFORMS, strategy="masked", synthetic_missing=0.0, seed=0):
    """Target matrix: one column per task, plus the selectivity flag last.

    The flag travels with the molecule so the training loader can shuffle.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}")

    act_cols = [f"{iso}_active" for iso in tasks]
    y = sub_df[act_cols].to_numpy(dtype=float).copy()
    sel = sub_df[SEL_COL].to_numpy(dtype=float).copy()

    target_col = f"{TARGET}_active"
    if target_col not in act_cols:
        return np.column_stack([y, sel]), None
    t = act_cols.index(target_col)

    if synthetic_missing > 0:
        known = np.flatnonzero(~np.isnan(y[:, t]))
        n_hide = int(round(synthetic_missing * len(known)))
        hidden = np.random.default_rng(seed).choice(known, size=n_hide, replace=False)
        y[hidden, t] = np.nan

    keep = None
    if strategy == "inactive":
        y[np.isnan(y[:, t]), t] = 0.0
    elif strategy == "dropped":
        keep = ~np.isnan(y[:, t])
        y, sel = y[keep], sel[keep]

    return np.column_stack([y, sel]), keep


def make_loader(sub_df, y, keep=None, shuffle=False, batch_size=BATCH_SIZE):
    smiles = sub_df[INPUT_COL].to_numpy()
    if keep is not None:
        smiles = smiles[keep]
    points = [data.MoleculeDatapoint.from_smi(s, row) for s, row in zip(smiles, y)]
    dset = data.MoleculeDataset(points, featurizer=featurizers.SimpleMoleculeMolGraphFeaturizer())
    return data.build_dataloader(dset, batch_size=batch_size, shuffle=shuffle)


def unpack(batch):
    bmg = batch.bmg if hasattr(batch, "bmg") else batch[0]
    Y = batch.Y if hasattr(batch, "Y") else batch[1]
    bmg.to(DEVICE)
    Y = Y.to(DEVICE)
    return bmg, Y[:, :-1], Y[:, -1]


# model and losses

class MultiTaskMPNN(nn.Module):
    def __init__(self, n_tasks=len(ISOFORMS), hidden_dim=HIDDEN_DIM, depth=DEPTH):
        super().__init__()
        self.message_passing = BondMessagePassing(d_h=hidden_dim, depth=depth)
        self.agg = NormAggregation()
        self.ffn = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                                 nn.Linear(hidden_dim, n_tasks))

    def forward(self, bmg, return_embedding=False):
        h = self.agg(self.message_passing(bmg), bmg.batch)
        return h if return_embedding else self.ffn(h)


def masked_bce(logits, targets):
    mask = ~torch.isnan(targets)
    safe = torch.where(mask, targets, torch.zeros_like(targets))
    per_elem = nn.functional.binary_cross_entropy_with_logits(logits, safe, reduction="none")
    return (per_elem * mask.float()).sum() / mask.float().sum().clamp(min=1.0)


def selectivity_margin(logits, sel_flags, targets, a3_idx=0, margin=MARGIN):
    """Hinge on z_a3 - max(z_other), in logit space.

    Selective compounds should reach the margin. Compounds the screen called
    non-selective while still ALDH1A3-active get the opposite term, so the loss
    cannot inflate the gap for every compound. Unknown selectivity gets no term.
    """
    n_tasks = logits.shape[1]
    if n_tasks < 2:
        return logits.new_zeros(())

    others = [i for i in range(n_tasks) if i != a3_idx]
    gap = logits[:, a3_idx] - logits[:, others].max(dim=1).values

    known = ~torch.isnan(sel_flags)
    is_selective = known & (sel_flags > 0.5)
    is_nonselective = known & (sel_flags <= 0.5) & (targets[:, a3_idx] > 0.5)

    terms = []
    if is_selective.any():
        terms.append(torch.clamp(margin - gap[is_selective], min=0.0))
    if is_nonselective.any():
        # Non-selective means under five-fold apart, not that another isoform
        # wins, so this side only asks that the gap stays closed.
        terms.append(torch.clamp(gap[is_nonselective], min=0.0))
    if not terms:
        return logits.new_zeros(())
    return torch.cat(terms).mean()


def combined_loss(logits, targets, sel_flags, lam, a3_idx=0, margin=MARGIN):
    loss = masked_bce(logits, targets)
    if lam > 0:
        loss = loss + lam * selectivity_margin(
            logits, sel_flags, torch.nan_to_num(targets, nan=0.0), a3_idx, margin)
    return loss


# training

def train_model(train_loader, val_loader, n_tasks, lam=0.0, a3_idx=0, margin=MARGIN,
                epochs=EPOCHS, patience=PATIENCE, lr=LEARNING_RATE, seed=0):
    """Best epoch is chosen on validation masked BCE only, so arms with
    different lambda are selected the same way."""
    set_seed(seed)
    model = MultiTaskMPNN(n_tasks=n_tasks).to(DEVICE)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)

    best_loss, best_state, best_epoch, stale = float("inf"), None, -1, 0
    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            bmg, targets, sel = unpack(batch)
            loss = combined_loss(model(bmg), targets, sel, lam, a3_idx, margin)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

        model.eval()
        total, n_batches = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                bmg, targets, _ = unpack(batch)
                total += masked_bce(model(bmg), targets).item()
                n_batches += 1
        val_loss = total / max(n_batches, 1)

        if val_loss < best_loss:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(best_state)
    return model, {"best_epoch": best_epoch, "best_val_bce": best_loss, "epochs_run": epoch + 1}


def predict(model, loader):
    model.eval()
    probs, targets, sel = [], [], []
    with torch.no_grad():
        for batch in loader:
            bmg, y, s = unpack(batch)
            probs.append(torch.sigmoid(model(bmg)))
            targets.append(y)
            sel.append(s)
    return (torch.cat(probs).cpu().numpy(), torch.cat(targets).cpu().numpy(),
            torch.cat(sel).cpu().numpy())


# metrics

METRICS = ("prc_auc", "f1", "mcc", "precision", "recall")


def classification_metrics(y_true, y_prob, threshold=0.5):
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return {k: float("nan") for k in METRICS}
    y_pred = (y_prob >= threshold).astype(int)
    return {"prc_auc": average_precision_score(y_true, y_prob),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "mcc": matthews_corrcoef(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0)}


def evaluate(probs, targets, sel_flags, tasks=ISOFORMS):
    out = {}
    for t, iso in enumerate(tasks):
        mask = ~np.isnan(targets[:, t])
        for name, value in classification_metrics(targets[mask, t], probs[mask, t]).items():
            out[f"{iso}_{name}"] = value

    if TARGET not in tasks or len(tasks) < 2:
        return out

    a3 = tasks.index(TARGET)
    others = [i for i in range(len(tasks)) if i != a3]
    gap = probs[:, a3] - probs[:, others].max(axis=1)

    known = ~np.isnan(sel_flags)
    y_sel = (sel_flags[known] > 0.5).astype(int)
    sel_pred = ((probs[:, a3] >= 0.5) & (gap > 0)).astype(int)[known]

    if len(np.unique(y_sel)) == 2:
        out["sel_prc_auc"] = average_precision_score(y_sel, gap[known])
        out["sel_f1"] = f1_score(y_sel, sel_pred, zero_division=0)
        out["sel_mcc"] = matthews_corrcoef(y_sel, sel_pred)
        out["sel_precision"] = precision_score(y_sel, sel_pred, zero_division=0)
        out["sel_recall"] = recall_score(y_sel, sel_pred, zero_division=0)

    # Ranking rate on selective compounds alone is what the margin term
    # maximises, so it is reported for both groups and as a balanced figure.
    pairwise = probs[:, a3][:, None] > probs[:, others]
    is_sel = known & (sel_flags > 0.5)
    is_nonsel = known & (sel_flags <= 0.5) & (targets[:, a3] > 0.5)

    rate_sel = pairwise[is_sel].mean() if is_sel.sum() else float("nan")
    rate_nonsel = pairwise[is_nonsel].mean() if is_nonsel.sum() else float("nan")
    out["sel_ranking_rate_selective"] = rate_sel
    out["sel_ranking_rate_nonselective"] = rate_nonsel
    out["sel_ranking_rate_balanced"] = np.mean([rate_sel, 1.0 - rate_nonsel])
    out["n_selective"] = int(is_sel.sum())
    out["n_nonselective_active"] = int(is_nonsel.sum())
    return out


# fold runner

def run_fold(df, folds, fold_i, tasks=ISOFORMS, strategy="masked", lam=0.0, margin=MARGIN,
             synthetic_missing=0.0, epochs=EPOCHS, seed=None):
    """Validation and test always use the true labels, so every arm is scored
    against the same ground truth."""
    seed = fold_i if seed is None else seed
    train_df, val_df, test_df = fold_frames(df, folds, fold_i)
    a3_idx = tasks.index(TARGET) if TARGET in tasks else 0

    y_train, keep = build_targets(train_df, tasks, strategy, synthetic_missing, seed)
    y_val, _ = build_targets(val_df, tasks)
    y_test, _ = build_targets(test_df, tasks)

    model, history = train_model(
        make_loader(train_df, y_train, keep, shuffle=True),
        make_loader(val_df, y_val),
        n_tasks=len(tasks), lam=lam, a3_idx=a3_idx, margin=margin,
        epochs=epochs, seed=seed)

    probs, targets, sel = predict(model, make_loader(test_df, y_test))

    row = {"fold": fold_i, "seed": seed, "tasks": "+".join(tasks), "strategy": strategy,
           "lambda": lam, "margin": margin, "synthetic_missing": synthetic_missing,
           "n_train": len(y_train), "n_test": len(test_df)}
    row.update(history)
    row.update(evaluate(probs, targets, sel, tasks))
    return row, model


# results

def log(message):
    """Appends one line to results/log.txt, with a timestamp."""
    import datetime
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(RESULTS_DIR / "log.txt", "a") as fh:
        fh.write(f"[{stamp}] {message}\n")


def append_result(filename, row):
    """Written after every fold, so a dropped session costs one fold."""
    path = RESULTS_DIR / filename
    path.parent.mkdir(parents=True, exist_ok=True)

    if not path.exists():
        with open(path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)
        return path

    existing = pd.read_csv(path)
    new_cols = [c for c in row if c not in existing.columns]
    if new_cols:
        # Single task rows carry fewer columns than multi task rows, so the
        # header has to grow rather than reject the row.
        existing = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
        existing.to_csv(path, index=False)
    else:
        with open(path, "a", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(existing.columns), restval="")
            writer.writerow({k: row.get(k, "") for k in existing.columns})
    return path


def read_results(filename):
    return pd.read_csv(RESULTS_DIR / filename)


def already_done(filename, key):
    """True if a row matching key is in the results file, so a notebook rerun
    picks up where a dropped session stopped instead of duplicating folds."""
    path = RESULTS_DIR / filename
    if not path.exists():
        return False
    df = pd.read_csv(path)
    hit = pd.Series(True, index=df.index)
    for col, value in key.items():
        if col not in df.columns:
            return False
        hit &= df[col].astype(str) == str(value)
    return bool(hit.any())


def summarise(filename, group_cols, metrics):
    df = read_results(filename)
    return df.groupby(group_cols)[list(metrics)].agg(["mean", "std", "count"]).round(3)


def paired_test(a, b):
    """Paired comparison across folds. Wilcoxon is the one to quote: ten folds
    is too few to lean on the t-test's normality assumption."""
    from scipy import stats

    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    if len(a) < 3:
        return {"n": len(a), "mean_diff": float("nan"), "t_p": float("nan"),
                "wilcoxon_p": float("nan")}
    t_p = stats.ttest_rel(a, b).pvalue
    try:
        w_p = stats.wilcoxon(a, b).pvalue
    except ValueError:
        w_p = float("nan")
    return {"n": len(a), "mean_diff": float(np.mean(a - b)), "t_p": float(t_p),
            "wilcoxon_p": float(w_p)}


# fingerprint baseline

def morgan_matrix(smiles_list, radius=2, n_bits=2048):
    rows = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        rows.append(np.array(AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)))
    return np.vstack(rows)


def run_fingerprint_fold(df, folds, fold_i, isoform=TARGET, seed=None):
    """Single task on purpose: the graph arm it is compared against is also
    single task, so the comparison is representation only.

    The validation fold is dropped rather than used for training, so both arms
    see exactly the same training compounds and the same test fold.
    """
    seed = fold_i if seed is None else seed
    col = f"{isoform}_active"
    train_df, _, test_df = fold_frames(df, folds, fold_i)
    train_df = train_df.dropna(subset=[col])
    test_mask = test_df[col].notna().to_numpy()

    rf = RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=-1)
    rf.fit(morgan_matrix(train_df[INPUT_COL]), train_df[col].to_numpy(dtype=int))
    probs = rf.predict_proba(morgan_matrix(test_df[INPUT_COL][test_mask]))[:, 1]

    row = {"fold": fold_i, "seed": seed, "model": "fingerprint_rf", "isoform": isoform,
           "n_train": len(train_df), "n_test": int(test_mask.sum())}
    metrics = classification_metrics(test_df.loc[test_mask, col].to_numpy(dtype=int), probs)
    row.update({f"{isoform}_{k}": v for k, v in metrics.items()})
    return row, rf


def predict_smiles(model, smiles_list, n_tasks=len(ISOFORMS)):
    y = np.full((len(smiles_list), n_tasks + 1), np.nan)
    points = [data.MoleculeDatapoint.from_smi(s, row) for s, row in zip(smiles_list, y)]
    dset = data.MoleculeDataset(points, featurizer=featurizers.SimpleMoleculeMolGraphFeaturizer())
    probs, _, _ = predict(model, data.build_dataloader(dset, batch_size=BATCH_SIZE, shuffle=False))
    return probs
