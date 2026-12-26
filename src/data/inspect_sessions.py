
import pandas as pd

df = pd.read_csv("data/raw/events.csv")

# Sort interactions chronologically for each visitor
df = df.sort_values(
    ["visitorid", "timestamp"],
    kind="mergesort"
).reset_index(drop=True)

# Create session identifiers
SESSION_GAP = 30 * 60 * 1000

gaps = df.groupby("visitorid")["timestamp"].diff()

new_session = gaps.isna() | (gaps > SESSION_GAP)

df["session_num"] = (
    new_session.groupby(df["visitorid"])
    .cumsum()
    .astype("int32")
)

# Group events into sessions
group_cols = ["visitorid", "session_num"]

sessions = df.groupby(group_cols).agg(
    event_count=("itemid", "size"),
    unique_items=("itemid", "nunique"),
    start_time=("timestamp", "min"),
    end_time=("timestamp", "max"),
    event_types=("event", "nunique")
)

# Session duration in minutes
sessions["duration_minutes"] = (
    sessions["end_time"] - sessions["start_time"]
) / 60000

# Number of next-item training examples
sessions["training_examples"] = (
    sessions["event_count"] - 1
).clip(lower=0)

# Repeated item interactions
sessions["repeated_items"] = (
    sessions["event_count"] - sessions["unique_items"]
)

print("=" * 60)
print("1. TRAINING DATA OPPORTUNITY")
print("=" * 60)

print("Total sessions:", f"{len(sessions):,}")
print(
    "Sessions usable for next-item training:",
    f"{(sessions['event_count'] >= 2).sum():,}"
)
print(
    "Potential next-item training examples:",
    f"{sessions['training_examples'].sum():,}"
)

print("\n" + "=" * 60)
print("2. REPEATED ITEM INTERACTIONS")
print("=" * 60)

print(
    "Sessions containing repeated items:",
    f"{(sessions['repeated_items'] > 0).sum():,}"
)

print(
    "Total repeated interactions:",
    f"{sessions['repeated_items'].sum():,}"
)

print("\n" + "=" * 60)
print("3. SESSION DURATION")
print("=" * 60)

print(sessions["duration_minutes"].describe().round(2))

print("\nSessions lasting over 30 minutes:",
      (sessions["duration_minutes"] > 30).sum())

print("\n" + "=" * 60)
print("4. LONGEST SESSIONS")
print("=" * 60)

print(
    sessions.nlargest(10, "event_count")[
        ["event_count", "unique_items", "duration_minutes"]
    ]
)

print("\n" + "=" * 60)
print("5. EVENT TYPES IN MULTI-EVENT SESSIONS")
print("=" * 60)

multi_sessions = sessions[sessions["event_count"] >= 2].index

multi_df = df.set_index(group_cols).loc[multi_sessions]

print(multi_df["event"].value_counts())

print("\nSession inspection completed.")
