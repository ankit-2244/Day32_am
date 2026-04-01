"""
train_models.py
---------------
Train Decision Tree and Random Forest models for loan approval.
Includes hyperparameter tuning with RandomizedSearchCV.
"""

import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler


FEATURE_COLS = [
    "annual_income", "credit_score", "loan_amount",
    "employment_years", "debt_to_income", "num_credit_cards",
]
TARGET_COL = "approved"
RANDOM_STATE = 42


def split_data(df, test_size: float = 0.2):
    """Split dataframe into train/test sets."""
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]
    return train_test_split(X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y)


def train_decision_tree(X_train, y_train, max_depth: int = 4) -> DecisionTreeClassifier:
    """Train a Decision Tree with fixed depth."""
    dt = DecisionTreeClassifier(
        max_depth=max_depth,
        criterion="gini",
        min_samples_leaf=10,
        random_state=RANDOM_STATE,
    )
    dt.fit(X_train, y_train)
    return dt


def tune_random_forest(X_train, y_train, n_iter: int = 20, cv: int = 5) -> RandomForestClassifier:
    """
    Tune Random Forest using RandomizedSearchCV with 5-fold cross-validation.

    Returns the best estimator found during search.
    """
    param_distributions = {
        "n_estimators":      [100, 200, 300, 500],
        "max_depth":         [None, 5, 10, 15, 20],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf":  [1, 2, 4],
        "max_features":      ["sqrt", "log2", 0.5],
        "bootstrap":         [True, False],
    }

    rf_base = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
    search = RandomizedSearchCV(
        rf_base,
        param_distributions,
        n_iter=n_iter,
        cv=cv,
        scoring="roc_auc",
        verbose=0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    print(f"Best CV ROC-AUC: {search.best_score_:.4f}")
    print(f"Best params: {search.best_params_}")
    return search.best_estimator_


def train_extra_trees(X_train, y_train) -> ExtraTreesClassifier:
    """Train an ExtraTrees classifier with sensible defaults."""
    et = ExtraTreesClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=1,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    et.fit(X_train, y_train)
    return et
