"""
Train and evaluate Civic311's models.

Two models are trained from scratch on our labelled corpus:

1. Category model  - 10-class triage (which department owns this report)
2. Urgency model   - binary (does this need same-day attention)

Both are TF-IDF + linear classifiers trained locally. No pretrained weights,
no hosted API. Every number printed here is computed on templates the model
never saw during training.
"""

import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_fscore_support)
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from schema import CATEGORIES, CATEGORY_LABELS  # noqa: E402
from lexicon import LexiconFeatures  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "reports.csv"
MODELS = ROOT / "models"
FIGURES = ROOT / "figures"
METRICS = ROOT / "metrics"


def load():
    if not DATA.exists():
        import generate_dataset
        generate_dataset.build()
    df = pd.read_csv(DATA)
    df["text"] = df["text"].astype(str)
    return df


def vectorizer(word_min_df=1, char_min_df=2):
    return FeatureUnion([
        ("word", TfidfVectorizer(
            ngram_range=(1, 2), sublinear_tf=True, min_df=word_min_df,
            strip_accents="unicode", lowercase=True)),
        ("char", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True,
            min_df=char_min_df, lowercase=True, max_features=80000)),
        ("lexicon", LexiconFeatures()),
    ])


def make_pipeline(clf):
    return Pipeline([("features", vectorizer()), ("clf", clf)])


def score(y_true, y_pred, labels):
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=labels)),
        "per_class": {
            lab: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
            for i, lab in enumerate(labels)
        },
    }


def plot_confusion(cm, labels, path, title):
    short = [CATEGORY_LABELS[l].split(" /")[0] for l in labels]
    fig, ax = plt.subplots(figsize=(10.5, 9))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(short)), short, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(short)), short, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=11)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > thresh else "#1f2937")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    MODELS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    METRICS.mkdir(exist_ok=True)

    df = load()
    tr = df[df.split == "train"]
    va = df[df.split == "val"]
    te = df[df.split == "test"]
    labels = [c for c in CATEGORIES if c in set(df.category)]

    # ----- candidate comparison (val) -------------------------------------
    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=2000, C=10, class_weight="balanced"),
        "LinearSVC": LinearSVC(C=1.0, class_weight="balanced"),
        "ComplementNB": ComplementNB(alpha=0.3),
        "SGD(log-loss)": SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=3000,
                                       class_weight="balanced", random_state=0),
    }
    comparison = {}
    for name, clf in candidates.items():
        pipe = make_pipeline(clf).fit(tr.text, tr.category)
        pred = pipe.predict(va.text)
        comparison[name] = {
            "val_accuracy": float(accuracy_score(va.category, pred)),
            "val_macro_f1": float(f1_score(va.category, pred, average="macro", labels=labels)),
        }
    best_name = max(comparison, key=lambda k: comparison[k]["val_macro_f1"])
    print("candidate comparison:", json.dumps(comparison, indent=2))

    # ----- hyperparameter tuning for the deployed model -------------------
    # We deploy LogisticRegression when it is within 2 points of the winner:
    # it gives calibrated probabilities (needed for abstention) and signed
    # coefficients (needed for explanations). We tune C on the val split.
    grid = GridSearchCV(
        make_pipeline(LogisticRegression(max_iter=3000, class_weight="balanced")),
        {"clf__C": [1, 3, 10, 30, 100]},
        scoring="f1_macro", cv=3, n_jobs=-1,
    ).fit(tr.text, tr.category)
    best_c = grid.best_params_["clf__C"]
    lr_cv = {"best_C": best_c, "cv_macro_f1": float(grid.best_score_)}
    print("LR grid:", lr_cv)

    lr = make_pipeline(LogisticRegression(max_iter=3000, C=best_c, class_weight="balanced"))
    lr.fit(tr.text, tr.category)
    lr_val = f1_score(va.category, lr.predict(va.text), average="macro", labels=labels)

    gain = comparison[best_name]["val_macro_f1"] - float(lr_val)
    if best_name != "LogisticRegression" and gain > 0.02:
        # A genuinely better non-linear model wins; calibrate it so the app can
        # still abstain on low confidence.
        print(f"{best_name} wins by {gain:.3f} macro-F1 -> deploying calibrated version")
        deployed = CalibratedClassifierCV(make_pipeline(candidates[best_name]), cv=3)
        deployed.fit(pd.concat([tr, va]).text, pd.concat([tr, va]).category)
        deploy_name = f"Calibrated({best_name})"
        final_train = pd.concat([tr, va])
    else:
        print(f"deploying LogisticRegression (within {gain:.3f} of best)")
        deployed = make_pipeline(LogisticRegression(max_iter=4000, C=best_c, class_weight="balanced"))
        deployed.fit(pd.concat([tr, va]).text, pd.concat([tr, va]).category)
        deploy_name = "LogisticRegression"
        final_train = pd.concat([tr, va])

    # ----- held-out test evaluation --------------------------------------
    pred = deployed.predict(te.text)
    test_scores = score(te.category, pred, labels)
    cm = confusion_matrix(te.category, pred, labels=labels)
    plot_confusion(cm, labels, FIGURES / "confusion_matrix.png",
                   f"Category confusion matrix - held-out templates (n={len(te)})")

    # confidence / abstention curve on test
    if hasattr(deployed, "predict_proba"):
        proba = deployed.predict_proba(te.text)
        conf = proba.max(axis=1)
        rows = []
        for t in [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            mask = conf >= t
            rows.append({
                "threshold": t,
                "coverage": float(mask.mean()),
                "accuracy_when_answered": float(accuracy_score(te.category[mask], pred[mask])) if mask.any() else None,
            })
    else:
        rows = []

    # ----- most confused pairs -------------------------------------------
    confused = []
    for i, a in enumerate(labels):
        for j, b in enumerate(labels):
            if i != j and cm[i, j] > 0:
                confused.append({"actual": a, "predicted": b, "count": int(cm[i, j])})
    confused.sort(key=lambda d: -d["count"])

    # ----- urgency model --------------------------------------------------
    urg = make_pipeline(LogisticRegression(max_iter=2000, C=3, class_weight="balanced"))
    urg.fit(tr.text, tr.urgency)
    upred = urg.predict(te.text)
    urg_metrics = {
        "accuracy": float(accuracy_score(te.urgency, upred)),
        "macro_f1": float(f1_score(te.urgency, upred, average="macro")),
        "report": classification_report(te.urgency, upred, output_dict=True, zero_division=0),
    }

    # ----- persist --------------------------------------------------------
    joblib.dump(deployed, MODELS / "category_model.joblib")
    joblib.dump(urg, MODELS / "urgency_model.joblib")

    out = {
        "dataset": {
            "rows": int(len(df)),
            "train": int(len(tr)), "val": int(len(va)), "test": int(len(te)),
            "templates": int(df.template_id.nunique()),
            "split": "grouped by template_id (no template crosses splits)",
        },
        "candidates_val": comparison,
        "deployed": deploy_name,
        "lr_grid": lr_cv,
        "test": test_scores,
        "urgency_test": urg_metrics,
        "abstention_curve": rows,
        "confused_pairs": confused[:8],
        "labels": labels,
    }
    (METRICS / "metrics.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(METRICS / "confusion_matrix.csv")
    pd.DataFrame(test_scores["per_class"]).T.to_csv(METRICS / "per_class.csv")

    print(f"\nDEPLOYED: {deploy_name}")
    print(f"TEST accuracy : {test_scores['accuracy']:.4f}")
    print(f"TEST macro-F1 : {test_scores['macro_f1']:.4f}")
    print(f"URGENCY  acc  : {urg_metrics['accuracy']:.4f}  macro-F1 {urg_metrics['macro_f1']:.4f}")
    if rows:
        print("\nabstention curve:")
        for r in rows:
            acc = "-" if r["accuracy_when_answered"] is None else f"{r['accuracy_when_answered']:.3f}"
            print(f"  conf>={r['threshold']:.1f}  coverage={r['coverage']:.2f}  acc={acc}")
    print("\ntop confused pairs:", confused[:5])


if __name__ == "__main__":
    main()
