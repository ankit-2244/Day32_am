"""
data_generation.py
------------------
Generates a realistic synthetic loan approval dataset.

Logic:
- Higher credit score, income, employment years → more likely approved
- Higher debt_to_income, loan_amount → less likely approved
"""

import numpy as np
import pandas as pd


def generate_loan_data(n_samples: int = 2000, random_state: int = 42) -> pd.DataFrame:
    """
    Generate synthetic loan approval data with realistic relationships.

    Parameters
    ----------
    n_samples : int
        Number of records to generate (default: 2000)
    random_state : int
        Seed for reproducibility (default: 42)

    Returns
    -------
    pd.DataFrame
        DataFrame with features and target column 'approved'
    """
    rng = np.random.default_rng(random_state)

    # ── Features ──────────────────────────────────────────────────────────────
    annual_income = rng.normal(loc=60_000, scale=25_000, size=n_samples).clip(15_000, 250_000)
    credit_score = rng.normal(loc=680, scale=80, size=n_samples).clip(300, 850).astype(int)
    loan_amount = rng.normal(loc=25_000, scale=15_000, size=n_samples).clip(1_000, 100_000)
    employment_years = rng.exponential(scale=6, size=n_samples).clip(0, 40).round(1)
    debt_to_income = rng.beta(a=2, b=5, size=n_samples).round(3)          # 0–1, skewed low
    num_credit_cards = rng.poisson(lam=3, size=n_samples).clip(0, 15)

    # ── Approval logic (realistic score-based rule) ────────────────────────────
    approval_score = (
          0.40 * (credit_score - 300) / 550          # 0–1, highest weight
        + 0.20 * (annual_income / 250_000)            # normalised income
        + 0.15 * (1 - debt_to_income)                 # lower DTI is better
        + 0.15 * (employment_years / 40)              # more tenure = safer
        - 0.10 * (loan_amount / 100_000)              # larger loan = riskier
    )

    # Add noise so the boundary isn't perfectly deterministic
    approval_score += rng.normal(0, 0.05, size=n_samples)
    approved = (approval_score > 0.45).astype(int)

    df = pd.DataFrame({
        "annual_income":    annual_income.round(2),
        "credit_score":     credit_score,
        "loan_amount":      loan_amount.round(2),
        "employment_years": employment_years,
        "debt_to_income":   debt_to_income,
        "num_credit_cards": num_credit_cards,
        "approved":         approved,
    })

    return df


if __name__ == "__main__":
    df = generate_loan_data()
    df.to_csv("../data/synthetic_loan_data.csv", index=False)
    print(f"Dataset saved — shape: {df.shape}")
    print(df["approved"].value_counts(normalize=True).rename("proportion").round(3))
