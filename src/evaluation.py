"""
evaluation.py
-------------
Model evaluation utilities: metrics, decision rules, feature importance,
overfitting curve, and infographic visualizations.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, classification_report,
    roc_curve, ConfusionMatrixDisplay,
)
from sklearn.inspection import permutation_importance
from sklearn.tree import export_text, DecisionTreeClassifier

FEATURE_COLS = [
    "annual_income", "credit_score", "loan_amount",
    "employment_years", "debt_to_income", "num_credit_cards",
]


# ── Metrics ────────────────────────────────────────────────────────────────────

def evaluate_model(model, X_test, y_test, model_name: str = "Model") -> dict:
    """Return accuracy, F1, and ROC-AUC for a fitted classifier."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Model":   model_name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred),
        "ROC-AUC":  roc_auc_score(y_test, y_prob),
    }
    print(f"\n{'='*40}")
    print(f"  {model_name}")
    print(f"{'='*40}")
    for k, v in metrics.items():
        if k != "Model":
            print(f"  {k:12s}: {v:.4f}")
    return metrics


def compare_models(results: list) -> pd.DataFrame:
    """Display comparison table from list of metric dicts."""
    df = pd.DataFrame(results).set_index("Model")
    print("\n── Model Comparison ──────────────────────────────")
    print(df.round(4).to_string())
    return df


# ── Decision Rules ─────────────────────────────────────────────────────────────

def extract_decision_rules(dt: DecisionTreeClassifier, feature_names: list,
                            top_n: int = 3) -> list[str]:
    """
    Extract the top N decision paths (by sample count) from a Decision Tree.
    Returns human-readable rules like:
      IF credit_score <= 700 AND debt_to_income > 0.35 → REJECT
    """
    from sklearn.tree import _tree

    tree_ = dt.tree_
    feature_name = [
        feature_names[i] if i != _tree.TREE_UNDEFINED else "undefined!"
        for i in tree_.feature
    ]

    rules = []

    def recurse(node, depth, path_conditions):
        if tree_.feature[node] == _tree.TREE_UNDEFINED:
            # Leaf node
            values = tree_.value[node][0]
            total = sum(values)
            n_pos = values[1]
            label = "APPROVE" if values[1] >= values[0] else "REJECT"
            confidence = max(values) / total
            rule_str = " AND ".join(path_conditions) if path_conditions else "All"
            rules.append({
                "conditions": rule_str,
                "label": label,
                "confidence": confidence,
                "samples": int(total),
            })
        else:
            feat = feature_name[node]
            threshold = tree_.threshold[node]

            left_cond  = path_conditions + [f"{feat} <= {threshold:.2f}"]
            right_cond = path_conditions + [f"{feat} > {threshold:.2f}"]
            recurse(tree_.children_left[node],  depth + 1, left_cond)
            recurse(tree_.children_right[node], depth + 1, right_cond)

    recurse(0, 0, [])

    # Sort by samples (biggest coverage first) and return top N
    rules.sort(key=lambda r: -r["samples"])
    top_rules = rules[:top_n]

    print("\n── Top Decision Rules ────────────────────────────")
    for i, r in enumerate(top_rules, 1):
        print(f"  Rule {i}: IF {r['conditions']}")
        print(f"           → {r['label']} ({r['confidence']*100:.1f}% confidence, "
              f"{r['samples']} samples)\n")

    return top_rules


# ── Feature Importance ─────────────────────────────────────────────────────────

def plot_feature_importance(model, X_test, y_test,
                             feature_names: list,
                             model_name: str = "Model",
                             save_path: str = None):
    """Plot default vs permutation feature importance side-by-side."""
    # Default importances
    default_imp = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=True)

    # Permutation importances
    perm = permutation_importance(model, X_test, y_test, n_repeats=20,
                                  random_state=42, scoring="roc_auc")
    perm_imp = pd.Series(perm.importances_mean, index=feature_names).sort_values(ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Feature Importance — {model_name}", fontsize=14, fontweight="bold")

    default_imp.plot(kind="barh", ax=axes[0], color="#2196F3", alpha=0.85)
    axes[0].set_title("Default (Gini-based)")
    axes[0].set_xlabel("Importance")

    perm_imp.plot(kind="barh", ax=axes[1], color="#FF5722", alpha=0.85)
    axes[1].set_title("Permutation Importance (ROC-AUC drop)")
    axes[1].set_xlabel("Mean Importance")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


# ── Overfitting Curve ──────────────────────────────────────────────────────────

def plot_overfitting_curve(X, y, max_depths: list = None, save_path: str = None):
    """
    Train Decision Trees for each max_depth and plot train vs test accuracy.
    Helps identify the optimal depth before overfitting.
    """
    from sklearn.model_selection import train_test_split

    if max_depths is None:
        max_depths = list(range(1, 21))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    train_scores, test_scores = [], []
    for depth in max_depths:
        dt = DecisionTreeClassifier(max_depth=depth, random_state=42)
        dt.fit(X_train, y_train)
        train_scores.append(dt.score(X_train, y_train))
        test_scores.append(dt.score(X_test, y_test))

    optimal_depth = max_depths[np.argmax(test_scores)]

    plt.figure(figsize=(10, 5))
    plt.plot(max_depths, train_scores, "o-", label="Train Accuracy", color="#2196F3")
    plt.plot(max_depths, test_scores, "s-", label="Test Accuracy",  color="#FF5722")
    plt.axvline(optimal_depth, color="green", linestyle="--",
                label=f"Optimal Depth = {optimal_depth}")
    plt.xlabel("max_depth")
    plt.ylabel("Accuracy")
    plt.title("Overfitting Curve — Decision Tree")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"\nOptimal max_depth = {optimal_depth}  "
          f"(test accuracy = {max(test_scores):.4f})")
    return optimal_depth


# ── ROC Curve ─────────────────────────────────────────────────────────────────

def plot_roc_curves(models: dict, X_test, y_test, save_path: str = None):
    """Plot ROC curves for multiple models on the same axes."""
    colors = ["#2196F3", "#FF5722", "#4CAF50"]
    plt.figure(figsize=(8, 6))

    for (name, model), color in zip(models.items(), colors):
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=color, linewidth=2)

    plt.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves — Model Comparison")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


# ── Infographic (Part D) ───────────────────────────────────────────────────────

def create_model_comparison_infographic(save_path: str = None):
    """
    Matplotlib infographic comparing Decision Tree, Random Forest, and
    Logistic Regression for a non-technical audience.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 10))
    fig.patch.set_facecolor("#1E1E2E")
    fig.suptitle("ML Model Comparison for Non-Technical Audiences",
                 fontsize=18, fontweight="bold", color="white", y=0.97)

    models = [
        {
            "name": "Decision Tree",
            "color": "#42A5F5",
            "icon": "🌳",
            "when_to_use": [
                "Need explainable decisions",
                "Regulators require clear rules",
                "Small / medium datasets",
                "Quick prototype needed",
            ],
            "pros": ["Highly interpretable", "No feature scaling needed",
                     "Handles non-linear data", "Fast training"],
            "cons": ["Prone to overfitting", "Unstable (high variance)",
                     "Biased toward features\nwith many values"],
            "interpretability": 9,
            "accuracy":         6,
            "speed":            9,
        },
        {
            "name": "Random Forest",
            "color": "#66BB6A",
            "icon": "🌲🌲🌲",
            "when_to_use": [
                "High accuracy is priority",
                "Complex feature interactions",
                "Medium / large datasets",
                "Can tolerate lower explainability",
            ],
            "pros": ["High accuracy", "Resistant to overfitting",
                     "Handles missing data well", "Built-in feature importance"],
            "cons": ["Harder to explain", "Slower than single tree",
                     "High memory for large forests"],
            "interpretability": 5,
            "accuracy":         9,
            "speed":            6,
        },
        {
            "name": "Logistic Regression",
            "color": "#FFA726",
            "icon": "📈",
            "when_to_use": [
                "Linear relationships expected",
                "Need probability outputs",
                "Very large datasets",
                "Maximum interpretability",
            ],
            "pros": ["Most interpretable (coefficients)",
                     "Very fast", "Probabilistic output",
                     "Works well on linear data"],
            "cons": ["Assumes linearity", "Needs feature scaling",
                     "Poor on complex patterns"],
            "interpretability": 10,
            "accuracy":          7,
            "speed":             10,
        },
    ]

    bar_labels = ["Interpretability", "Accuracy", "Speed"]

    for ax, m in zip(axes, models):
        ax.set_facecolor("#2D2D3F")

        # ── Title ──────────────────────────────────────────────────────────
        ax.text(0.5, 0.97, f"{m['icon']}  {m['name']}", transform=ax.transAxes,
                ha="center", va="top", fontsize=15, fontweight="bold", color=m["color"])

        # ── Score bars ─────────────────────────────────────────────────────
        bar_values = [m["interpretability"], m["accuracy"], m["speed"]]
        y_positions = [0.82, 0.74, 0.66]
        for label, val, yp in zip(bar_labels, bar_values, y_positions):
            ax.text(0.05, yp + 0.025, label, transform=ax.transAxes,
                    fontsize=9, color="lightgray", va="bottom")
            bar_ax = ax.inset_axes([0.05, yp - 0.02, 0.9, 0.04])
            bar_ax.barh([0], [val], color=m["color"], alpha=0.8, height=0.5)
            bar_ax.barh([0], [10], color="#555577", alpha=0.3, height=0.5)
            bar_ax.set_xlim(0, 10)
            bar_ax.axis("off")
            ax.text(0.95 * (val / 10) + 0.025, yp - 0.01,
                    f"{val}/10", transform=ax.transAxes,
                    fontsize=8, color=m["color"], va="center")

        # ── When to use ────────────────────────────────────────────────────
        ax.text(0.05, 0.60, "✅ When to Use:", transform=ax.transAxes,
                fontsize=10, fontweight="bold", color="#A5D6A7", va="top")
        for i, item in enumerate(m["when_to_use"]):
            ax.text(0.07, 0.55 - i * 0.06, f"• {item}", transform=ax.transAxes,
                    fontsize=8.5, color="white", va="top")

        # ── Pros ───────────────────────────────────────────────────────────
        ax.text(0.05, 0.32, "👍 Pros:", transform=ax.transAxes,
                fontsize=10, fontweight="bold", color="#80DEEA", va="top")
        for i, item in enumerate(m["pros"]):
            ax.text(0.07, 0.27 - i * 0.055, f"+ {item}", transform=ax.transAxes,
                    fontsize=8.5, color="#B2EBF2", va="top")

        # ── Cons ───────────────────────────────────────────────────────────
        ax.text(0.05, 0.06, "👎 Cons:", transform=ax.transAxes,
                fontsize=10, fontweight="bold", color="#FFAB91", va="top")
        for i, item in enumerate(m["cons"]):
            ax.text(0.07, 0.01 - i * 0.055, f"- {item}", transform=ax.transAxes,
                    fontsize=8.5, color="#FFCCBC", va="top")

        ax.set_xlim(0, 1)
        ax.set_ylim(-0.2, 1.0)
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
    plt.show()
    print("\n── Infographic Critique ──────────────────────────")
    print("  ✔  Visual clearly shows tradeoffs across 3 dimensions.")
    print("  ✔  Non-technical language: 'When to Use' section avoids jargon.")
    print("  ⚠  Scores (e.g., Accuracy 6/10 for DT) are heuristic, not")
    print("      dataset-specific — they vary greatly with data & tuning.")
    print("  ⚠  'Interpretability' conflates model transparency with")
    print("      practical explainability (e.g., SHAP can explain RF too).")
    print("  ⚠  Speed comparison ignores dataset size & hardware context.")
