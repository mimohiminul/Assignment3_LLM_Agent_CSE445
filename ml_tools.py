# ml_tools.py — Tool registry for the local ReAct ML agent
# Tools 1-3: baseline tools from the assignment reference code
# Tools 4-6: new tools added for Task 2.2
import json
import time
import warnings
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.model_selection import (train_test_split, cross_val_score,
                                     GridSearchCV, RandomizedSearchCV, StratifiedKFold)
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from sklearn.exceptions import ConvergenceWarning
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# Logistic Regression on unscaled wine / breast_cancer prints many
# ConvergenceWarnings; they only clutter the agent logs, so we hide them.
warnings.filterwarnings("ignore", category=ConvergenceWarning)

DATASETS = {
    "iris": load_iris,
    "wine": load_wine,
    "breast_cancer": load_breast_cancer
}


def _load_split(dataset_name: str, test_size: float = 0.2):
    """Shared helper: load a dataset and make the same stratified 80/20 split every time."""
    name = dataset_name.lower().strip()
    if name not in DATASETS:
        raise ValueError(f"Dataset '{name}' not found. Options: {list(DATASETS.keys())}")
    data = DATASETS[name]()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=test_size, random_state=42, stratify=data.target
    )
    return name, data, X_train, X_test, y_train, y_test


# =====================================================================
# Tool 1: dataset summary (baseline)
# =====================================================================
def load_dataset_summary(dataset_name: str) -> str:
    """Loads a standard benchmark dataset and returns summary statistics."""
    name = dataset_name.lower().strip()
    if name not in DATASETS:
        return json.dumps({"error": f"Unknown dataset '{name}'. Options: {list(DATASETS.keys())}"})
    data = DATASETS[name]()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    return json.dumps({
        "dataset": name,
        "n_samples": df.shape[0],
        "n_features": len(data.feature_names),
        "feature_names": list(data.feature_names),
        "classes": [str(c) for c in np.unique(data.target)],
        "missing_values": int(df.isnull().sum().sum())
    })


# =====================================================================
# Tool 2: Scikit-Learn training (baseline + fold scores for statistics)
# =====================================================================
def train_sklearn_model(dataset_name: str, model_type: str, test_size: float = 0.2) -> str:
    """Trains a Scikit-Learn model (decision_tree, logistic_regression, random_forest)."""
    name = dataset_name.lower().strip()
    if name not in DATASETS:
        return json.dumps({"error": f"Dataset '{name}' not found."})
    data = DATASETS[name]()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=test_size, random_state=42,
        stratify=data.target
    )
    model_type = model_type.lower().strip()
    if model_type == "decision_tree":
        clf = DecisionTreeClassifier(max_depth=4, random_state=42)
    elif model_type == "logistic_regression":
        clf = LogisticRegression(max_iter=1000, random_state=42)
    elif model_type == "random_forest":
        clf = RandomForestClassifier(n_estimators=50, random_state=42)
    else:
        return json.dumps({"error": f"Unsupported model '{model_type}'."})
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    cv_scores = cross_val_score(clf, data.data, data.target, cv=5)
    return json.dumps({
        "model": model_type,
        "dataset": name,
        "test_accuracy": round(acc, 4),
        "cv_mean_accuracy": round(float(cv_scores.mean()), 4),
        "cv_std": round(float(cv_scores.std()), 4),
        # added: the 5 individual fold scores, used later for the paired t-test
        "cv_fold_scores": [round(float(s), 4) for s in cv_scores]
    })


# =====================================================================
# Tool 3: PyTorch MLP (baseline)
# =====================================================================
def train_pytorch_mlp(dataset_name: str, hidden_dim: int = 32, epochs: int = 50,
                      lr: float = 0.01) -> str:
    """Trains a PyTorch Multilayer Perceptron on the selected classification dataset."""
    name = dataset_name.lower().strip()
    if name not in DATASETS:
        return json.dumps({"error": f"Dataset '{name}' not found."})
    data = DATASETS[name]()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42,
        stratify=data.target
    )
    mean, std = X_train.mean(axis=0), X_train.std(axis=0) + 1e-7
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.long)
    X_val_t = torch.tensor(X_test, dtype=torch.float32)
    y_val_t = torch.tensor(y_test, dtype=torch.long)

    model = nn.Sequential(
        nn.Linear(X_train.shape[1], hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, len(np.unique(data.target)))
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for _ in range(epochs):
        optimizer.zero_grad()
        loss = criterion(model(X_t), y_t)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        test_preds = torch.argmax(model(X_val_t), dim=1)
        acc = (test_preds == y_val_t).float().mean().item()

    return json.dumps({
        "framework": "PyTorch",
        "dataset": name,
        "hidden_dim": hidden_dim,
        "epochs": epochs,
        "final_loss": round(float(loss.item()), 4),
        "test_accuracy": round(acc, 4)
    })


# =====================================================================
# Tool 4 (NEW): hyperparameter tuning with GridSearchCV / RandomizedSearchCV
# =====================================================================
def tune_hyperparameters(dataset_name: str, model_type: str = "svc",
                         search: str = "grid", cv: int = 5, n_iter: int = 20) -> str:
    """Tunes SVC or Decision Tree hyperparameters with grid search or randomized search."""
    name, data, X_train, X_test, y_train, y_test = _load_split(dataset_name)
    model_type = model_type.lower().strip()
    search = search.lower().strip()

    if model_type == "svc":
        # SVC uses distances, so the features must be scaled first.
        # Putting the scaler inside the Pipeline means it is re-fitted on every
        # CV training fold, so no information leaks from the validation fold.
        estimator = Pipeline([("scaler", StandardScaler()),
                              ("clf", SVC(random_state=42))])
        grid = {"clf__C": [0.1, 1, 10, 100],
                "clf__gamma": ["scale", 0.01, 0.001],
                "clf__kernel": ["rbf", "linear"]}
        distributions = {"clf__C": loguniform(1e-2, 1e3),      # sample C on a log scale
                         "clf__gamma": loguniform(1e-4, 1e-1),
                         "clf__kernel": ["rbf", "linear"]}
    elif model_type == "decision_tree":
        estimator = Pipeline([("clf", DecisionTreeClassifier(random_state=42))])
        grid = {"clf__max_depth": [2, 3, 4, 5, 6, None],
                "clf__min_samples_split": [2, 5, 10],
                "clf__criterion": ["gini", "entropy"]}
        distributions = {"clf__max_depth": randint(2, 12),
                         "clf__min_samples_split": randint(2, 20),
                         "clf__criterion": ["gini", "entropy"]}
    else:
        raise ValueError(f"Invalid model_type '{model_type}'. Use 'svc' or 'decision_tree'.")

    if cv < 2:
        raise ValueError(f"Invalid parameter cv={cv}. cv must be at least 2.")
    folds = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    if search == "grid":
        searcher = GridSearchCV(estimator, grid, cv=folds, scoring="accuracy", n_jobs=-1)
    elif search == "random":
        searcher = RandomizedSearchCV(estimator, distributions, n_iter=n_iter, cv=folds,
                                      scoring="accuracy", random_state=42, n_jobs=-1)
    else:
        raise ValueError(f"Invalid search '{search}'. Use 'grid' or 'random'.")

    start = time.time()
    searcher.fit(X_train, y_train)           # search only on the training split
    elapsed = time.time() - start
    test_acc = accuracy_score(y_test, searcher.predict(X_test))   # best model, refit on all training data

    best = {k.replace("clf__", ""): (round(float(v), 5) if isinstance(v, (float, np.floating)) else v)
            for k, v in searcher.best_params_.items()}
    return json.dumps({
        "tool": "tune_hyperparameters",
        "dataset": name,
        "model": model_type,
        "search": search,
        "candidates_evaluated": len(searcher.cv_results_["params"]),
        "best_params": best,
        "best_cv_accuracy": round(float(searcher.best_score_), 4),
        "test_accuracy": round(float(test_acc), 4),
        "search_time_s": round(elapsed, 2)
    }, default=str)


# =====================================================================
# Tool 5 (NEW): dimensionality reduction (PCA) and sequential feature selection
# =====================================================================
def feature_engineering_pipeline(dataset_name: str, method: str = "pca",
                                 n_components: int = 5, cv: int = 5) -> str:
    """Builds StandardScaler -> (PCA or SequentialFeatureSelector) -> LogisticRegression
    and compares it against the same model trained on all features."""
    name, data, X_train, X_test, y_train, y_test = _load_split(dataset_name)
    method = method.lower().strip()
    n_features = data.data.shape[1]

    # Shape check: we cannot keep more components/features than the data has.
    if not (1 <= n_components < n_features):
        raise ValueError(f"Shape mismatch: n_components={n_components} but dataset "
                         f"'{name}' has only {n_features} features (need 1 <= n_components < {n_features}).")

    base_clf = LogisticRegression(max_iter=2000, random_state=42)
    if method == "pca":
        reducer = PCA(n_components=n_components, random_state=42)
    elif method == "sfs":
        # Forward selection: start with 0 features, add the one that improves
        # inner-CV accuracy the most, repeat until n_components are chosen.
        reducer = SequentialFeatureSelector(LogisticRegression(max_iter=2000),
                                            n_features_to_select=n_components,
                                            direction="forward", cv=3)
    else:
        raise ValueError(f"Invalid method '{method}'. Use 'pca' or 'sfs'.")

    pipe = Pipeline([("scaler", StandardScaler()), ("reduce", reducer), ("clf", base_clf)])
    full = Pipeline([("scaler", StandardScaler()), ("clf", base_clf)])   # baseline: all features

    folds = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    start = time.time()
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=folds)
    full_scores = cross_val_score(full, X_train, y_train, cv=folds)
    pipe.fit(X_train, y_train)
    test_acc = accuracy_score(y_test, pipe.predict(X_test))
    elapsed = time.time() - start

    result = {
        "tool": "feature_engineering_pipeline",
        "dataset": name,
        "method": method,
        "original_features": n_features,
        "reduced_features": n_components,
        "cv_mean_accuracy": round(float(cv_scores.mean()), 4),
        "cv_std": round(float(cv_scores.std()), 4),
        "all_features_cv_accuracy": round(float(full_scores.mean()), 4),
        "test_accuracy": round(float(test_acc), 4),
        "time_s": round(elapsed, 2)
    }
    if method == "pca":
        ratio = pipe.named_steps["reduce"].explained_variance_ratio_
        result["explained_variance_retained"] = round(float(ratio.sum()), 4)
    else:
        mask = pipe.named_steps["reduce"].get_support()
        result["selected_features"] = [f for f, keep in zip(data.feature_names, mask) if keep]
    return json.dumps(result)


# =====================================================================
# Tool 6 (NEW): deeper PyTorch network with BatchNorm, Dropout and an LR scheduler
# =====================================================================
class DeepClassifier(nn.Module):
    """Each hidden block = Linear -> BatchNorm1d -> ReLU -> Dropout."""
    def __init__(self, in_dim, hidden_dims, n_classes, dropout):
        super().__init__()
        layers, prev = [], in_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))     # output layer: raw logits
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_deep_pytorch(dataset_name: str, hidden_dims: list = None, dropout: float = 0.3,
                       epochs: int = 60, lr: float = 0.01, batch_size: int = 32,
                       scheduler: str = "step") -> str:
    """Trains a deep MLP (BatchNorm1d + Dropout) with mini-batches and a learning-rate scheduler."""
    if hidden_dims is None:
        hidden_dims = [64, 32]
    if isinstance(hidden_dims, int):
        hidden_dims = [hidden_dims]
    if not (0.0 <= dropout < 1.0):
        raise ValueError(f"Invalid parameter dropout={dropout}. It must be in [0, 1).")
    if batch_size < 2:
        raise ValueError(f"Invalid parameter batch_size={batch_size}. BatchNorm1d needs batch_size >= 2.")
    scheduler = scheduler.lower().strip()
    if scheduler not in ("step", "plateau", "cosine"):
        raise ValueError(f"Invalid scheduler '{scheduler}'. Use 'step', 'plateau' or 'cosine'.")

    torch.manual_seed(42)                     # reproducible weights, dropout masks and batches
    name, data, X_train, X_test, y_train, y_test = _load_split(dataset_name)
    # carve a validation set out of the training data (used by the plateau scheduler)
    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2,
                                                random_state=42, stratify=y_train)
    mean, std = X_tr.mean(axis=0), X_tr.std(axis=0) + 1e-7     # statistics from training part only
    to_t = lambda a: torch.tensor((a - mean) / std, dtype=torch.float32)
    X_tr_t, X_val_t, X_test_t = to_t(X_tr), to_t(X_val), to_t(X_test)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    y_val_t = torch.tensor(y_val, dtype=torch.long)
    y_test_t = torch.tensor(y_test, dtype=torch.long)

    # drop_last=True: a final batch of size 1 would crash BatchNorm1d in training mode
    loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=batch_size,
                        shuffle=True, drop_last=True)

    n_classes = len(np.unique(data.target))
    model = DeepClassifier(X_tr_t.shape[1], hidden_dims, n_classes, dropout)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    if scheduler == "step":
        sched = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)   # halve LR every 20 epochs
    elif scheduler == "plateau":
        sched = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    else:
        sched = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()                         # Dropout ON, BatchNorm uses batch statistics
        epoch_loss = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            if not torch.isfinite(loss):      # NaN / inf guard for the self-healing agent
                raise FloatingPointError(f"NaN loss detected at epoch {epoch} with lr={lr}. "
                                         f"The learning rate is probably too high.")
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(xb)
        epoch_loss /= (len(loader) * batch_size)

        model.eval()                          # Dropout OFF, BatchNorm uses running statistics
        with torch.no_grad():
            val_loss = criterion(model(X_val_t), y_val_t).item()
        if scheduler == "plateau":
            sched.step(val_loss)              # reduce LR when validation loss stops improving
        else:
            sched.step()
    elapsed = time.time() - start

    model.eval()
    with torch.no_grad():
        val_acc = (model(X_val_t).argmax(1) == y_val_t).float().mean().item()
        test_acc = (model(X_test_t).argmax(1) == y_test_t).float().mean().item()

    return json.dumps({
        "tool": "train_deep_pytorch",
        "dataset": name,
        "architecture": f"{X_tr_t.shape[1]} -> " + " -> ".join(
            f"[{h} BN ReLU Drop{dropout}]" for h in hidden_dims) + f" -> {n_classes}",
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "scheduler": scheduler,
        "initial_lr": lr,
        "final_lr": round(optimizer.param_groups[0]["lr"], 6),
        "epochs": epochs,
        "final_train_loss": round(epoch_loss, 4),
        "final_val_loss": round(val_loss, 4),
        "val_accuracy": round(val_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "train_time_s": round(elapsed, 2)
    })


AVAILABLE_TOOLS = {
    "load_dataset_summary": load_dataset_summary,
    "train_sklearn_model": train_sklearn_model,
    "train_pytorch_mlp": train_pytorch_mlp,
    "tune_hyperparameters": tune_hyperparameters,
    "feature_engineering_pipeline": feature_engineering_pipeline,
    "train_deep_pytorch": train_deep_pytorch
}
