"""Train and evaluate the SMS spam / scam detector.

Usage:
    python train.py              # train + evaluate, write results to outputs/
    python train.py --download   # first download the UCI dataset

Outputs (in outputs/):
    metrics.txt                  accuracy, precision, recall, F1 for every test set
    confusion_public.png         confusion matrix on the UCI test set
    confusion_own.png            confusion matrix on the team's own messages
    roc_curve.png                ROC curves (one-vs-rest) for spam and scam
    false_positives.csv          legitimate messages wrongly flagged
    false_negatives.csv          spam/scam messages that got through
    threshold_tradeoff.csv       false alarms vs missed spam at different thresholds
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, auc,
                             classification_report, confusion_matrix, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

from data_loader import UCI_FILE, download_uci, load_own, load_uci
from model import LABELS, build_pipeline, save_model, MODEL_PATH

OUT = Path(__file__).parent / "outputs"
SEED = 42


def unwanted(labels):
    """Collapse to two classes: ham vs unwanted (spam or scam)."""
    return np.where(np.asarray(labels) == "ham", "ham", "unwanted")


def split_data():
    uci, own = load_uci(), load_own()
    uci_tr, uci_te = train_test_split(uci, test_size=0.2, stratify=uci["label"], random_state=SEED)
    # Half of the team's own messages help train the scam class; the other half
    # is kept aside for the separate "own messages" evaluation.
    strat = own["label"] + "_" + own["category"].where(own["label"] == "scam", "x")
    own_tr, own_te = train_test_split(own, test_size=0.5, stratify=strat, random_state=SEED)
    train = pd.concat([uci_tr, own_tr], ignore_index=True)
    return train, uci_te.reset_index(drop=True), own_te.reset_index(drop=True)


def tune(train):
    grid = GridSearchCV(
        build_pipeline(),
        {"nb__alpha": [0.01, 0.03, 0.1, 0.3, 1.0],
         "features__rules__weight": [1.0, 2.0, 3.0]},
        scoring="f1_macro",
        cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
        n_jobs=-1,
    )
    grid.fit(train["text"], train["label"])
    bp = grid.best_params_
    return bp["nb__alpha"], bp["features__rules__weight"], grid.best_score_


def report_block(name, y_true, y_pred, labels):
    lines = [f"=== {name} ({len(y_true)} messages) ===",
             f"3-class accuracy (ham/spam/scam): {accuracy_score(y_true, y_pred):.4f}",
             f"2-class accuracy (ham vs unwanted): {accuracy_score(unwanted(y_true), unwanted(y_pred)):.4f}",
             classification_report(y_true, y_pred, labels=labels, zero_division=0)]
    return "\n".join(lines)


def plot_confusion(y_true, y_pred, labels, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(cm, display_labels=labels)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc(pipe, test, path):
    """One-vs-rest ROC: each curve treats one class as 'positive'."""
    probs = pipe.predict_proba(test["text"])
    classes = list(pipe.named_steps["nb"].classes_)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    curves = [("spam", probs[:, classes.index("spam")], test["label"] == "spam"),
              ("scam", probs[:, classes.index("scam")], test["label"] == "scam"),
              ("unwanted (spam+scam)", 1 - probs[:, classes.index("ham")], test["label"] != "ham")]
    for name, score, truth in curves:
        if truth.sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(truth, score)
        ax.plot(fpr, tpr, label=f"{name}  AUC = {auc(fpr, tpr):.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="random guess")
    ax.set_xlabel("False positive rate (legit messages flagged)")
    ax.set_ylabel("True positive rate (spam/scam caught)")
    ax.set_title("ROC curve – combined test set")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def threshold_table(pipe, test):
    """How many legit messages get flagged vs how much spam slips through,
    if a message is flagged when P(spam)+P(scam) >= threshold."""
    classes = list(pipe.named_steps["nb"].classes_)
    score = 1 - pipe.predict_proba(test["text"])[:, classes.index("ham")]
    is_bad = (test["label"] != "ham").to_numpy()
    rows = []
    for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        flagged = score >= t
        rows.append({
            "threshold": t,
            "false_alarms (ham flagged)": int((flagged & ~is_bad).sum()),
            "missed (spam/scam passed)": int((~flagged & is_bad).sum()),
            "false_alarm_rate": round((flagged & ~is_bad).sum() / max((~is_bad).sum(), 1), 4),
            "miss_rate": round((~flagged & is_bad).sum() / max(is_bad.sum(), 1), 4),
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="download the UCI dataset first")
    args = ap.parse_args()
    if args.download or not UCI_FILE.exists():
        download_uci()

    OUT.mkdir(exist_ok=True)
    train, uci_te, own_te = split_data()
    print(f"Train: {len(train)} | UCI test: {len(uci_te)} | own test: {len(own_te)}")
    print("Train label counts:", train["label"].value_counts().to_dict())

    alpha, weight, cv_f1 = tune(train)
    print(f"Best alpha = {alpha}, rule weight = {weight} (cross-validated macro F1 = {cv_f1:.4f})")

    # Ablation: does adding the rule features help?
    results = []
    for use_rules in (False, True):
        p = build_pipeline(alpha=alpha, use_rules=use_rules, rule_weight=weight).fit(train["text"], train["label"])
        results.append((use_rules,
                        accuracy_score(unwanted(uci_te["label"]), unwanted(p.predict(uci_te["text"]))),
                        accuracy_score(own_te["label"], p.predict(own_te["text"]))))

    pipe = build_pipeline(alpha=alpha, rule_weight=weight).fit(train["text"], train["label"])
    save_model(pipe)

    uci_pred = pipe.predict(uci_te["text"])
    own_pred = pipe.predict(own_te["text"])
    both = pd.concat([uci_te, own_te], ignore_index=True)
    both["pred"] = np.concatenate([uci_pred, own_pred])

    text = [f"Multinomial Naive Bayes, alpha = {alpha}, rule weight = {weight}, CV macro-F1 = {cv_f1:.4f}",
            f"Training messages: {len(train)}  {train['label'].value_counts().to_dict()}\n",
            report_block("Public UCI test set", uci_te["label"], uci_pred, ["ham", "spam", "scam"]),
            "Note: UCI only has ham/spam labels. Spam predicted as 'scam' still counts as\n"
            "caught in the 2-class accuracy (many UCI spams are prize/lottery scams).\n",
            report_block("Own collected messages (held out)", own_te["label"], own_pred, LABELS),
            "=== Rule features ablation ===",
            "rules  | UCI 2-class acc | own 3-class acc"]
    text += [f"{'yes' if r else 'no ':5}  | {a:.4f}          | {b:.4f}" for r, a, b in results]

    # Per-category recall on own scam messages
    scams = own_te[own_te["label"] == "scam"].assign(pred=own_pred[own_te["label"] == "scam"])
    text.append("\n=== Own scam messages: caught per category ===")
    for cat, g in scams.groupby("category"):
        text.append(f"{cat:12} {int((g['pred'] == 'scam').sum())}/{len(g)} labelled scam, "
                    f"{int((g['pred'] != 'ham').sum())}/{len(g)} flagged (spam or scam)")

    fp = both[(both["label"] == "ham") & (both["pred"] != "ham")]
    fn = both[(both["label"] != "ham") & (both["pred"] == "ham")]
    fp[["source", "category", "text", "label", "pred"]].to_csv(OUT / "false_positives.csv", index=False)
    fn[["source", "category", "text", "label", "pred"]].to_csv(OUT / "false_negatives.csv", index=False)
    text.append(f"\nFalse positives (legit flagged): {len(fp)} of {int((both['label'] == 'ham').sum())} ham")
    text.append(f"False negatives (spam/scam missed): {len(fn)} of {int((both['label'] != 'ham').sum())}")

    tt = threshold_table(pipe, both)
    tt.to_csv(OUT / "threshold_tradeoff.csv", index=False)
    text.append("\n=== Threshold trade-off (combined test set) ===\n" + tt.to_string(index=False))

    plot_confusion(uci_te["label"], uci_pred, ["ham", "spam", "scam"], "UCI test set", OUT / "confusion_public.png")
    plot_confusion(own_te["label"], own_pred, LABELS, "Own collected messages", OUT / "confusion_own.png")
    plot_roc(pipe, both, OUT / "roc_curve.png")

    report = "\n".join(text)
    (OUT / "metrics.txt").write_text(report, encoding="utf-8")
    print(report)
    print(f"\nModel saved to {MODEL_PATH}\nPlots and CSVs saved to {OUT}")


if __name__ == "__main__":
    main()
