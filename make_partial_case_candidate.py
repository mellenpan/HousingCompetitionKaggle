"""Targeted diagnostic blend for test homes matching the rare partial-sale pattern."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
best = pd.read_csv(HERE / "submission_fresh.csv")
with_outliers = pd.read_csv(HERE / "submission_keep_outliers.csv")
test = pd.read_csv(HERE / "test.csv")

if not best["Id"].equals(with_outliers["Id"]) or not best["Id"].equals(test["Id"]):
    raise ValueError("Submission Ids do not match the test rows.")

# Train contains two similarly large, new, high-quality Edwards homes sold as
# partial sales. Only apply a compromise where that full pattern appears.
rare_profile = (
    (test["GrLivArea"] > 4500)
    & (test["OverallQual"] >= 10)
    & (test["Neighborhood"] == "Edwards")
    & (test["SaleType"] == "New")
    & (test["SaleCondition"] == "Partial")
    & (test["YearBuilt"] >= 2007)
)

prices = best["SalePrice"].to_numpy().copy()
base_log = np.log1p(best.loc[rare_profile, "SalePrice"].to_numpy())
outlier_log = np.log1p(with_outliers.loc[rare_profile, "SalePrice"].to_numpy())
prices[rare_profile.to_numpy()] = np.expm1(0.5 * base_log + 0.5 * outlier_log)

out = pd.DataFrame({"Id": best["Id"], "SalePrice": prices})
path = HERE / "submission_partial_case.csv"
out.to_csv(path, index=False)
print("Adjusted matching test IDs:", test.loc[rare_profile, "Id"].tolist())
print("Saved", path, "with", len(out), "rows")
