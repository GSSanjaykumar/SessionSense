
import pandas as pd

# Load events
df = pd.read_csv("data/raw/events.csv")

# Convert timestamps and sort chronologically per visitor
df = df.sort_values(
    ["visitorid", "timestamp"],
    kind="mergesort"
).reset_index(drop=True)

# -----------------------------------------
# 1. Visitor activity distribution
# -----------------------------------------

visitor_activity = df.groupby("visitorid").size()

print("=" * 60)
print("VISITOR ACTIVITY DISTRIBUTION")
print("=" * 60)

print("Exactly 1 event:", (visitor_activity == 1).sum())
print("Exactly 2 events:", (visitor_activity == 2).sum())
print("3-5 events:", visitor_activity.between(3, 5).sum())
print("6-10 events:", visitor_activity.between(6, 10).sum())
print("More than 10:", (visitor_activity > 10).sum())

print("\nPercentage with only 1 event:",
      round((visitor_activity == 1).mean() * 100, 2), "%")

# -----------------------------------------
# 2. Create sessions
# -----------------------------------------

SESSION_GAP = 30 * 60 * 1000  # 30 minutes in milliseconds

time_gap = (
    df.groupby("visitorid")["timestamp"]
    .diff()
)

# A new session starts at the first event
# or when inactivity exceeds 30 minutes.
new_session = time_gap.isna() | (time_gap > SESSION_GAP)

df["session_num"] = (
    new_session.groupby(df["visitorid"])
    .cumsum()
    .astype("int32")
)

# -----------------------------------------
# 3. Session statistics
# -----------------------------------------

session_lengths = (
    df.groupby(["visitorid", "session_num"])
    .size()
)

print("\n" + "=" * 60)
print("SESSION STATISTICS")
print("=" * 60)

print("Total sessions:", f"{len(session_lengths):,}")
print("Average events/session:", round(session_lengths.mean(), 2))
print("Median events/session:", session_lengths.median())
print("Maximum events/session:", session_lengths.max())

print("\nSessions with only 1 event:",
      (session_lengths == 1).sum())

print("Sessions with 2+ events:",
      (session_lengths >= 2).sum())

print("Sessions with 3+ events:",
      (session_lengths >= 3).sum())

print("\nPercentage of sessions with 2+ events:",
      round((session_lengths >= 2).mean() * 100, 2), "%")

# -----------------------------------------
# 4. Session length distribution
# -----------------------------------------

print("\n" + "=" * 60)
print("SESSION LENGTH DISTRIBUTION")
print("=" * 60)

print(
    pd.cut(
        session_lengths,
        bins=[0, 1, 2, 5, 10, 50, float("inf")],
        labels=["1", "2", "3-5", "6-10", "11-50", "50+"]
    ).value_counts(sort=False)
)

print("\nSession analysis completed.")
