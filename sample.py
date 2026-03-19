"""
NumPy Sample Dataset Analysis
Covers: descriptive stats, normalization, correlation, outlier detection,
        percentiles, and basic linear regression.
"""

import numpy as np

# ── 1. Generate a reproducible sample dataset ────────────────────────────────
rng = np.random.default_rng(seed=42)

N = 200  # number of observations

age        = rng.integers(18, 65, size=N).astype(float)
experience = age - 18 + rng.normal(0, 2, N)          # correlated with age
salary     = 30_000 + experience * 2_500 + rng.normal(0, 5_000, N)
score      = rng.uniform(0, 100, size=N)

# Introduce a few outliers
salary[[10, 50, 150]] = [200_000, 1_000, 180_000]

dataset = np.column_stack([age, experience, salary, score])
columns = ["Age", "Experience (yrs)", "Salary ($)", "Score"]

print("=" * 60)
print("  NUMPY SAMPLE DATASET ANALYSIS")
print("=" * 60)
print(f"\nDataset shape : {dataset.shape}  ({N} rows × {len(columns)} cols)")
print(f"Columns       : {', '.join(columns)}\n")


# ── 2. Descriptive Statistics ────────────────────────────────────────────────
print("─" * 60)
print("DESCRIPTIVE STATISTICS")
print("─" * 60)

stats = {
    "Mean"    : np.mean(dataset, axis=0),
    "Median"  : np.median(dataset, axis=0),
    "Std Dev" : np.std(dataset, axis=0, ddof=1),
    "Min"     : np.min(dataset, axis=0),
    "Max"     : np.max(dataset, axis=0),
}

header = f"{'Statistic':<12}" + "".join(f"{c:>20}" for c in columns)
print(header)
print("-" * len(header))
for stat_name, values in stats.items():
    row = f"{stat_name:<12}" + "".join(f"{v:>20.2f}" for v in values)
    print(row)


# ── 3. Percentiles ───────────────────────────────────────────────────────────
print("\n" + "─" * 60)
print("PERCENTILES  (25th / 50th / 75th / 95th)")
print("─" * 60)

pcts = [25, 50, 75, 95]
header = f"{'Percentile':<12}" + "".join(f"{c:>20}" for c in columns)
print(header)
print("-" * len(header))
for p in pcts:
    vals = np.percentile(dataset, p, axis=0)
    row  = f"{str(p)+'th':<12}" + "".join(f"{v:>20.2f}" for v in vals)
    print(row)


# ── 4. Correlation Matrix ────────────────────────────────────────────────────
print("\n" + "─" * 60)
print("CORRELATION MATRIX")
print("─" * 60)

corr = np.corrcoef(dataset.T)
col_w = 18
header = f"{'':>{col_w}}" + "".join(f"{c[:col_w-2]:>{col_w}}" for c in columns)
print(header)
for i, row_label in enumerate(columns):
    row = f"{row_label[:col_w-2]:>{col_w}}" + "".join(f"{corr[i,j]:>{col_w}.4f}" for j in range(len(columns)))
    print(row)


# ── 5. Outlier Detection  (IQR method) ───────────────────────────────────────
print("\n" + "─" * 60)
print("OUTLIER DETECTION  (IQR method)")
print("─" * 60)

for i, col in enumerate(columns):
    col_data = dataset[:, i]
    q1, q3   = np.percentile(col_data, [25, 75])
    iqr      = q3 - q1
    lower    = q1 - 1.5 * iqr
    upper    = q3 + 1.5 * iqr
    outliers = col_data[(col_data < lower) | (col_data > upper)]
    print(f"  {col:<20}  IQR={iqr:>10.2f}  bounds=[{lower:.2f}, {upper:.2f}]  outliers={len(outliers)}")


# ── 6. Min-Max Normalization ─────────────────────────────────────────────────
print("\n" + "─" * 60)
print("MIN-MAX NORMALIZATION  (first 5 rows shown)")
print("─" * 60)

col_min    = dataset.min(axis=0)
col_max    = dataset.max(axis=0)
normalized = (dataset - col_min) / (col_max - col_min)

header = "".join(f"{c[:18]:>20}" for c in columns)
print(header)
for row in normalized[:5]:
    print("".join(f"{v:>20.4f}" for v in row))


# ── 7. Simple Linear Regression  (Experience → Salary) ───────────────────────
print("\n" + "─" * 60)
print("LINEAR REGRESSION  (Experience → Salary)")
print("─" * 60)

x = dataset[:, 1]   # experience
y = dataset[:, 2]   # salary

# Closed-form: β = (XᵀX)⁻¹ Xᵀy
X      = np.column_stack([np.ones(N), x])
coeffs = np.linalg.lstsq(X, y, rcond=None)[0]
y_pred = X @ coeffs
ss_res = np.sum((y - y_pred) ** 2)
ss_tot = np.sum((y - np.mean(y)) ** 2)
r2     = 1 - ss_res / ss_tot

print(f"  Intercept : {coeffs[0]:>12.2f}")
print(f"  Slope     : {coeffs[1]:>12.2f}  ($ per year of experience)")
print(f"  R²        : {r2:>12.4f}")
print(f"\n  Interpretation: Each additional year of experience is")
print(f"  associated with a ${coeffs[1]:,.0f} increase in salary.")
print(f"  The model explains {r2*100:.1f}% of salary variance.")


print("\n" + "=" * 60)
print("  ANALYSIS COMPLETE")
print("=" * 60)