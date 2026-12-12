import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Load CSV file
df = pd.read_csv("data.csv")

# Step 2: Display dataset
print("First 5 Rows:")
print(df.head())

# Step 3: Basic data analysis
print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# Step 4: Calculate average
average = df["Sales"].mean()

print("\nAverage Sales:", average)

# Other calculations
print("Maximum Sales:", df["Sales"].max())
print("Minimum Sales:", df["Sales"].min())
print("Total Sales:", df["Sales"].sum())

# Step 5: Bar Chart
plt.figure(figsize=(8, 5))
plt.bar(df["Product"], df["Sales"], color="skyblue")

plt.title("Product-wise Sales")
plt.xlabel("Products")
plt.ylabel("Sales")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Step 6: Scatter Plot
plt.figure(figsize=(8, 5))
plt.scatter(df["Sales"], df["Profit"], color="green")

plt.title("Sales vs Profit")
plt.xlabel("Sales")
plt.ylabel("Profit")
plt.grid(True)
plt.show()

# Step 7: Heatmap
plt.figure(figsize=(7, 5))

correlation = df[["Sales", "Profit", "Quantity"]].corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    linewidths=0.5
)

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

# Step 8: Insights and Observations
print("\n--- Insights and Observations ---")

print("1. Average Sales:", average)

highest = df.loc[df["Sales"].idxmax()]
print("2. Highest Selling Product:", highest["Product"])

lowest = df.loc[df["Sales"].idxmin()]
print("3. Lowest Selling Product:", lowest["Product"])

print("4. Correlation between Sales and Profit:")
print(df["Sales"].corr(df["Profit"]))

print("\nData Analysis Completed Successfully!")
