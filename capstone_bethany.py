"""
ISM2411 Capstone: Arena Ticket Sales Analysis
Author: Bethany Landsaw
Date: December 3rd, 2026

Business Questions:
1. How does the average number of days before the event that tickets
   are purchased differ across event types?
2. How does the average ticket price differ across sales channels?
3. How does the average ticket price differ across seat sections?

AI Disclosure: I used ChatGPT to check my code, help me understand
pandas syntax, and organize my script.
"""

import pandas as pd
import matplotlib.pyplot as plt

# 1. LOAD
df = pd.read_csv("data/capstone_ticket_sales.csv")

print(df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# Data quality observations:
# Purchase Date has 36 missing values.
# Sales Channel has 103 missing values.
# Days Before Event has 110 missing values.
# The maximum of 9,999 tickets is extremely high and should
# be investigated before analysis.
# The minimum is 0 tickets, which should also be checked.
# The column names use capital letters, and some contain spaces.
# Changing them to lowercase with underscores will make them
# easier to reference consistently in the code.

print("Duplicate rows:", df.duplicated().sum())
# The dataset contains 40 duplicate rows.

# 2. CLEAN
# Remove duplicate rows so the same order is not counted twice.
df = df.drop_duplicates()
print("Duplicate rows after cleaning:", df.duplicated().sum())

print(df["Event Type"].value_counts(dropna=False))
# Event Type values have inconsistent capitalization.
# Some values are misspelled, and some have extra spaces.

print(pd.to_datetime(df["Purchase Date"], errors="coerce", format="mixed").isna().sum())
# After removing duplicates, 35 dates were missing and
# 20 non-missing entries could not be converted.

print(df["Ticket Price"].dtype)
print(df["Ticket Price"].head(10))
# Ticket prices are stored as text and include dollar signs.

print(df["Ticket Price"].str.startswith("-").sum())
# There are 118 ticket price entries that start with a minus sign.
# According to the dataset instructions, these represent refunds.

df.columns = df.columns.str.lower().str.replace(" ", "_")
print(df.columns.tolist())

# Check missing dates and non-missing dates that cannot be parsed.
parsed_dates = pd.to_datetime(
    df["purchase_date"], errors="coerce", format="mixed"
)

print("Originally missing dates:", df["purchase_date"].isna().sum())
print(
    "Non-missing dates that could not be parsed:",
    (df["purchase_date"].notna() & parsed_dates.isna()).sum()
)

df["purchase_date"] = pd.to_datetime(
    df["purchase_date"], errors="coerce", format="mixed"
)
print(df["purchase_date"].dtype)
print("Dates without a valid value:", df["purchase_date"].isna().sum())
# Convert purchase dates to datetime. Missing or invalid dates
# become NaT, so their rows remain available for analyses
# that do not require a valid purchase date.

df["ticket_price"] = df["ticket_price"].str.replace("$", "", regex=False)
df["ticket_price"] = df["ticket_price"].str.replace(",", "", regex=False)
df["ticket_price"] = pd.to_numeric(df["ticket_price"], errors="coerce")
# Convert ticket prices from text to numbers so they can be
# used in further calculations.

print(df["ticket_price"].dtype)
print(df["ticket_price"].head())
print("Missing ticket prices:", df["ticket_price"].isna().sum())
df["event_type"] = df["event_type"].str.strip().str.title()
df["event_type"] = df["event_type"].replace({"Concrt": "Concert"})
df["event_type"] = df["event_type"].str.replace(r"\s+", " ", regex=True)
print(df["event_type"].value_counts(dropna=False))
# Standardize capitalization and remove extra spaces so event
# types are grouped consistently.
# Correct "Concrt" to "Concert" so those orders are grouped together.
df["sales_channel"] = df["sales_channel"].fillna("Unknown")
print(df["sales_channel"].value_counts(dropna=False))
# Label missing sales channels as Unknown so the orders can be
# kept without guessing where they were purchased.

print(df["tickets"].value_counts().sort_index())
print(df[df["tickets"].isin([0, 9999])])

df["tickets"] = df["tickets"].replace([0, 9999], float("nan"))
print("Missing ticket quantities:", df["tickets"].isna().sum())
# Mark 0 and 9999 as missing because their correct quantities
# are unknown. Quantity-based calculations will not include them.

print("Missing days before event:", df["days_before_event"].isna().sum())
# Keep missing days_before_event values rather than guessing.
# Exclude these orders only from calculations that need purchase timing.

print("Negative ticket prices:", (df["ticket_price"] < 0).sum())
# Keep negative ticket prices because they represent refunds.
# Include or exclude them depending on the calculation.

print(df["seat_section"].value_counts(dropna=False))
print(df["fan_type"].value_counts(dropna=False))
print("Missing or invalid purchase dates:", df["purchase_date"].isna().sum())
# Keep orders with missing or invalid dates without guessing a date.
# Exclude them only from calculations that require a purchase date.

print("Cleaned dataset shape:", df.shape)
print(df.isnull().sum())

# 3. DERIVED COLUMNS
# No derived columns are needed for the current business questions.

# 4. DESCRIPTIVE SUMMARY
print(df["days_before_event"].describe())

# 5. BUSINESS QUESTION 1
# How does the average number of days before the event that
# tickets are purchased differ across event types?

average_days = df.groupby("event_type")["days_before_event"].mean()
print(average_days)

average_days.plot(kind="bar")
plt.title("Average Days Before Event by Event Type")
plt.xlabel("Event Type")
plt.ylabel("Average Days Before Event")
plt.tight_layout()
plt.savefig("charts/average_days_by_event.png", dpi=150, bbox_inches="tight")
plt.show()
# On average, comedy tickets were purchased 15.97 days before the event,
# compared with 14.41 days for hockey tickets.

# 6. BUSINESS QUESTION 2
# How does the average ticket price differ across sales channels?
# Exclude negative ticket prices because they represent refunds.
# This lets me compare prices for ticket sales.
sales = df[df["ticket_price"] >= 0]
average_price_channel = sales.groupby("sales_channel")["ticket_price"].mean()
print(average_price_channel)

average_price_channel.plot(kind="bar")
plt.title("Average Ticket Price by Sales Channel")
plt.xlabel("Sales Channel")
plt.ylabel("Average Ticket Price ($)")
plt.tight_layout()
plt.savefig("charts/average_price_by_channel.png", dpi=150, bbox_inches="tight")
plt.show()
# The average ticket price for Reseller was $115.96, compared with
# $86.03 for Box Office, excluding refunds.

# 7. BUSINESS QUESTION 3
# How does the average ticket price differ across seat sections?
average_price_section = sales.groupby("seat_section")["ticket_price"].mean()
print(average_price_section)

average_price_section.plot(kind="bar")
plt.title("Average Ticket Price by Seat Section")
plt.xlabel("Seat Section")
plt.ylabel("Average Ticket Price ($)")
plt.tight_layout()
plt.savefig("charts/average_price_by_section.png", dpi=150, bbox_inches="tight")
plt.show()
# The average ticket price for a Suite was $437.82, compared with
# $52.39 for the Upper Bowl, excluding refunds.

# 8. SAVE CLEAN DATA

df.to_csv("data/clean_data.csv", index=False)
print("Cleaned data saved.")