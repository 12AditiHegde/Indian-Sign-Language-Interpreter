
import pandas as pd
from pathlib import Path

# Input report
input_file = Path("data/processed/detection_comparison.csv")

# Output reports
output_file = Path("data/processed/class_detection_summary.csv")

# Read detection results
df = pd.read_csv(input_file)

# Calculate average detection rate for each class
summary = df.pivot_table(
    index="class",
    columns="confidence",
    values="detection_rate",
    aggfunc="mean"
).reset_index()

# Rename columns
summary = summary.rename(columns={
    0.5: "confidence_0_5",
    0.3: "confidence_0_3"
})

# Calculate improvement
summary["improvement"] = (
    summary["confidence_0_3"] -
    summary["confidence_0_5"]
).round(2)

# Sort by improvement
summary = summary.sort_values(
    by="improvement",
    ascending=False
)

# Display results
print("\n========== CLASS-WISE DETECTION SUMMARY ==========\n")

print(summary.to_string(index=False))

# Overall averages
print("\n========== OVERALL AVERAGES ==========")

print(
    "Confidence 0.5:",
    round(df[df["confidence"] == 0.5]["detection_rate"].mean(), 2),
    "%"
)

print(
    "Confidence 0.3:",
    round(df[df["confidence"] == 0.3]["detection_rate"].mean(), 2),
    "%"
)

# Save summary
summary.to_csv(output_file, index=False)

print("\nSummary saved to:", output_file)
print("\nAnalysis completed!")
