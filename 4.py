import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

# ============================================================
# 1. Load & Preprocess the Statlog (German Credit) Dataset
# ============================================================
print("=" * 60)
print("Application 4: Credit Risk & Loan Default Prediction")
print("Dataset: Statlog German Credit (UCI ML Repository)")
print("=" * 60)

# --- Load raw data (space-separated, no header) ---
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data'
col_names = [
    'status_checking', 'duration', 'credit_history', 'purpose',
    'credit_amount', 'savings', 'employment', 'installment_rate',
    'personal_status', 'other_debtors', 'residence', 'property',
    'age', 'other_plans', 'housing', 'existing_credits', 'job',
    'dependents', 'telephone', 'foreign_worker', 'target'
]

import os
if os.path.exists('german_credit.csv'):
    df = pd.read_csv('german_credit.csv')
    df.columns = col_names
else:
    df = pd.read_csv(url, header=None, sep=' ', names=col_names)
    df.to_csv('german_credit.csv', index=False)

print(f"Loaded {len(df)} loan applicants with {df.shape[1]-1} features.")

# --- Target: 1 = Good (no default), 2 = Bad (default) ---
# Convert to binary: 0 = Good (repaid), 1 = Bad (default)
df['default'] = (df['target'] == 2).astype(int)
df.drop('target', axis=1, inplace=True)

# --- Protected attribute for fairness: age ---
# Split into young (<= 30) vs old (> 30)
df['age_group'] = (df['age'] <= 30).astype(int)  # 1 = young, 0 = old

# --- Encode categorical features ---
cat_cols = df.select_dtypes(include='object').columns.tolist()
le_dict = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le

# --- Prepare feature matrix ---
# Exclude raw age as well as age_group so the protected attribute is used for fairness auditing,
# not directly by the credit scoring models.
feature_cols = [c for c in df.columns if c not in ['default', 'age', 'age_group']]
X_all = df[feature_cols].values
y_all = df['default'].values
age_groups = df['age_group'].values
credit_amounts = df['credit_amount'].values
loan_durations = df['duration'].values  # Duration in months

# --- Train/Test split (fixed for reproducibility) ---
X_train, X_test, y_train, y_test, age_train, age_test, \
    amounts_train, amounts_test, dur_train, dur_test = \
    train_test_split(X_all, y_all, age_groups, credit_amounts, loan_durations,
                     test_size=0.3, random_state=42, stratify=y_all)

# --- Scale features ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Train: {len(X_train)}, Test: {len(X_test)}")
print(f"Default rate: {y_all.mean()*100:.1f}%")
print(f"Protected attribute: age_group (young <= 30)")
print(f"Mean loan amount: {credit_amounts.mean():.0f} DM, Mean duration: {loan_durations.mean():.0f} months")

# ============================================================
# 2. Define the Multi-Objective Problem
# ============================================================
class CreditRiskProblem(ElementwiseProblem):
    """
    Decision Variables (6):
        x[0]: model_type       - 0=LogReg, 1=RandomForest, 2=GradientBoosting (continuous [0,2], rounded)
        x[1]: threshold        - Classification threshold [0.1, 0.9]
        x[2]: reg_strength     - Regularization / inverse complexity [0.01, 10.0]
        x[3]: max_depth        - Tree depth (for RF/GBM) [2, 20] (rounded)
        x[4]: class_weight_ratio - Cost of FN vs FP [1, 10]
        x[5]: min_credit_score - Lending policy: min credit amount threshold [0, 5000]

    Objectives (3, all minimized):
        f1: -Profit            (maximize profit -> minimize negative profit)
        f2: 1 - AUC            (maximize AUC -> minimize 1-AUC)
        f3: 1 - Fairness       (maximize fairness -> minimize 1-fairness)
    """

    def __init__(self, X_tr, y_tr, X_te, y_te, age_te, amounts_te, dur_te):
        self.X_tr = X_tr
        self.y_tr = y_tr
        self.X_te = X_te
        self.y_te = y_te
        self.age_te = age_te
        self.amounts_te = amounts_te
        self.dur_te = dur_te  # Loan duration in months

        super().__init__(
            n_var=6,
            n_obj=3,
            n_ieq_constr=0,
            xl=np.array([0.0, 0.1, 0.01, 2.0, 1.0, 0.0]),
            xu=np.array([2.0, 0.9, 10.0, 20.0, 10.0, 5000.0])
        )

    def _evaluate(self, x, out, *args, **kwargs):
        model_type = int(round(x[0]))
        threshold = x[1]
        reg_strength = x[2]
        max_depth = int(round(x[3]))
        class_weight_ratio = x[4]
        min_credit_threshold = x[5]

        # --- Build the model based on decision variables ---
        sample_weight = np.ones(len(self.y_tr))
        # Increase weight for default cases (FN is more costly)
        sample_weight[self.y_tr == 1] = class_weight_ratio

        try:
            if model_type == 0:
                # Logistic Regression
                model = LogisticRegression(
                    C=1.0 / max(reg_strength, 0.01),
                    max_iter=200,
                    solver='lbfgs',
                    random_state=42
                )
                model.fit(self.X_tr, self.y_tr, sample_weight=sample_weight)

            elif model_type == 1:
                # Random Forest
                model = RandomForestClassifier(
                    n_estimators=30,
                    max_depth=max_depth,
                    min_samples_leaf=max(1, int(reg_strength)),
                    random_state=42,
                    n_jobs=-1
                )
                model.fit(self.X_tr, self.y_tr, sample_weight=sample_weight)

            else:
                # Gradient Boosting
                model = GradientBoostingClassifier(
                    n_estimators=30,
                    max_depth=max_depth,
                    learning_rate=0.1,
                    min_samples_leaf=max(1, int(reg_strength)),
                    random_state=42
                )
                model.fit(self.X_tr, self.y_tr, sample_weight=sample_weight)

            # --- Predict probabilities on test set ---
            y_prob = model.predict_proba(self.X_te)[:, 1]

        except Exception:
            # If model fails, return worst-case objectives
            out["F"] = [0.0, 1.0, 1.0]
            return

        # --- Apply lending policy: reject if credit_amount < min threshold ---
        # This simulates a business rule: some applicants are auto-rejected
        approved_mask = self.amounts_te >= min_credit_threshold
        if approved_mask.sum() == 0:
            out["F"] = [0.0, 1.0, 1.0]
            return

        # --- Apply classification threshold on approved applicants ---
        y_pred_approved = (y_prob[approved_mask] >= threshold).astype(int)
        y_true_approved = self.y_te[approved_mask]
        amounts_approved = self.amounts_te[approved_mask]
        age_approved = self.age_te[approved_mask]

        # Predicted default=1 means we REJECT the loan
        # Predicted default=0 means we APPROVE the loan
        loan_approved = (y_pred_approved == 0)
        dur_approved = self.dur_te[approved_mask]

        # ============ Objective 1: Maximize Profit ============
        # Per-loan profit using actual individual amounts and durations:
        #   Repaid loan (y=0):  revenue = credit_amount * annual_rate * (duration_months / 12)
        #   Defaulted loan (y=1): loss = full credit_amount, matching the assignment formula
        annual_rate = 0.15

        # Boolean masks for approved loans that repaid vs defaulted
        approved_and_repaid = loan_approved & (y_true_approved == 0)
        approved_and_defaulted = loan_approved & (y_true_approved == 1)

        # Revenue: sum of interest earned on each individual repaid loan
        revenue = np.sum(amounts_approved[approved_and_repaid] *
                         annual_rate * (dur_approved[approved_and_repaid] / 12.0))

        # Losses: sum of full principal on each individual defaulted loan
        losses = np.sum(amounts_approved[approved_and_defaulted])

        profit = revenue - losses
        neg_profit = -profit  # Minimize negative profit

        # ============ Objective 2: Maximize AUC-ROC ============
        try:
            if len(np.unique(y_true_approved)) < 2:
                auc = 0.5
            else:
                auc = roc_auc_score(y_true_approved, y_prob[approved_mask])
        except Exception:
            auc = 0.5
        one_minus_auc = 1.0 - auc  # Minimize 1-AUC

        # ============ Objective 3: Maximize Demographic Parity ============
        # Fairness = 1 - |P(approved | young) - P(approved | old)|
        young_mask = age_approved == 1
        old_mask = age_approved == 0

        if young_mask.sum() > 0 and old_mask.sum() > 0:
            approval_rate_young = loan_approved[young_mask].mean()
            approval_rate_old = loan_approved[old_mask].mean()
            dp_diff = abs(approval_rate_young - approval_rate_old)
            fairness = 1.0 - dp_diff
        else:
            fairness = 0.0
        one_minus_fairness = 1.0 - fairness  # Minimize 1-fairness

        out["F"] = [neg_profit, one_minus_auc, one_minus_fairness]


# ============================================================
# 3. Run NSGA-II Optimization
# ============================================================
print("\nStarting NSGA-II Multi-Objective Optimization...")
print("Decision Variables: model_type, threshold, regularization, max_depth, class_weight, min_credit")
print("Objectives: Maximize Profit | Maximize AUC | Maximize Fairness (Demographic Parity)")
print("-" * 60)

problem = CreditRiskProblem(X_train_scaled, y_train, X_test_scaled, y_test, age_test, amounts_test, dur_test)

algorithm = NSGA2(pop_size=50)

result = minimize(
    problem,
    algorithm,
    termination=('n_gen', 50),
    seed=1,
    verbose=True
)

# ============================================================
# 4. Extract and Display Pareto Front
# ============================================================
print("\n" + "=" * 60)
print("PARETO FRONT RESULTS")
print("=" * 60)

# Convert minimized objectives back to original scale
profit_vals = -result.F[:, 0]
auc_vals = 1.0 - result.F[:, 1]
fairness_vals = 1.0 - result.F[:, 2]

# Print a tabulation of selected Pareto points
print(f"\n{'#':>3} | {'Profit (DM)':>12} | {'AUC-ROC':>8} | {'Fairness':>9} | {'Model':>8} | {'Threshold':>9} | {'Depth':>5}")
print("-" * 80)

model_names = {0: 'LogReg', 1: 'RF', 2: 'GBM'}
# Select evenly spaced points for tabulation
n_pareto = len(result.F)
indices = np.linspace(0, n_pareto - 1, min(10, n_pareto), dtype=int)

for i, idx in enumerate(indices):
    m_type = int(round(result.X[idx, 0]))
    m_name = model_names.get(m_type, 'Unknown')
    print(f"{i+1:3d} | {profit_vals[idx]:12.2f} | {auc_vals[idx]:8.4f} | {fairness_vals[idx]:9.4f} | {m_name:>8} | {result.X[idx,1]:9.3f} | {int(round(result.X[idx,3])):5d}")

print(f"\nTotal Pareto-optimal solutions: {n_pareto}")

# ============================================================
# 5. Plot 2D Pareto Front (pair plots)
# ============================================================
print("\nGenerating Pareto front plots...")
plt.switch_backend('Agg')

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Plot 1: Profit vs AUC
axes[0].scatter(profit_vals, auc_vals, c='blue', alpha=0.7, edgecolors='k', linewidths=0.3)
axes[0].set_xlabel("Profit (DM)", fontweight='bold', fontsize=12)
axes[0].set_ylabel("AUC-ROC", fontweight='bold', fontsize=12)
axes[0].set_title("Trade-off: Profit vs Accuracy", fontweight='bold', fontsize=14)
axes[0].grid(True, linestyle='--', alpha=0.6)

# Plot 2: AUC vs Fairness
axes[1].scatter(auc_vals, fairness_vals, c='green', alpha=0.7, edgecolors='k', linewidths=0.3)
axes[1].set_xlabel("AUC-ROC", fontweight='bold', fontsize=12)
axes[1].set_ylabel("Fairness (Demographic Parity)", fontweight='bold', fontsize=12)
axes[1].set_title("Trade-off: Accuracy vs Fairness", fontweight='bold', fontsize=14)
axes[1].grid(True, linestyle='--', alpha=0.6)

# Plot 3: Profit vs Fairness
axes[2].scatter(profit_vals, fairness_vals, c='red', alpha=0.7, edgecolors='k', linewidths=0.3)
axes[2].set_xlabel("Profit (DM)", fontweight='bold', fontsize=12)
axes[2].set_ylabel("Fairness (Demographic Parity)", fontweight='bold', fontsize=12)
axes[2].set_title("Trade-off: Profit vs Fairness", fontweight='bold', fontsize=14)
axes[2].grid(True, linestyle='--', alpha=0.6)

plt.suptitle("Credit Risk MOO: Pareto Front Trade-offs", fontsize=18, fontweight='bold', y=1.05)
plt.tight_layout()
plt.savefig("pareto_front_credit_2d.png", dpi=300, bbox_inches='tight')
print("2D Pareto front saved to 'pareto_front_credit_2d.png'")

# ============================================================
# 6. Plot 3D Pareto Front
# ============================================================
fig3d = plt.figure(figsize=(10, 8))
ax3d = fig3d.add_subplot(111, projection='3d')

ax3d.scatter(profit_vals, auc_vals, fairness_vals, c='blue', marker='o', s=40, alpha=0.7)

ax3d.set_xlabel("Profit (DM)", labelpad=15, fontweight='bold')
ax3d.set_ylabel("AUC-ROC", labelpad=15, fontweight='bold')
ax3d.set_zlabel("")
ax3d.set_title("Credit Risk 3D Pareto Front\nProfit vs Accuracy vs Fairness", pad=20, fontsize=14, fontweight='bold')

ax3d.view_init(elev=25, azim=135)

ax3d.text2D(
    0.97, 0.50,
    "Fairness (0-1 score)",
    transform=ax3d.transAxes,
    rotation=90,
    va='center',
    ha='center',
    fontsize=11,
    fontweight='bold'
)
fig3d.subplots_adjust(left=0.02, right=0.90, top=0.88, bottom=0.02)
plt.savefig("pareto_front_credit_3d.png", dpi=300, bbox_inches='tight')
print("3D Pareto front saved to 'pareto_front_credit_3d.png'")

print("\nDone!")
