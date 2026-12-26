
import pandas as pd
from pathlib import Path

# -----------------------------------------
# Configuration
# -----------------------------------------

RAW_PATH = Path("data/raw/events.csv")
OUTPUT_DIR = Path("data/processed")

SESSION_GAP = 30 * 60 * 1000  # 30 minutes

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------------------
# 1. Load and sort events
# -----------------------------------------

print("Loading dataset...")

df = pd.read_csv(RAW_PATH)

print(f"Loaded {len(df):,} events.")

# Stable sorting preserves original row order when timestamps tie.
df = df.sort_values(
    ["visitorid", "timestamp"],
    kind="mergesort"
).reset_index(drop=True)

# -----------------------------------------
# 2. Create sessions
# -----------------------------------------

print("\nCreating sessions...")

gaps = df.groupby("visitorid")["timestamp"].diff()

new_session = gaps.isna() | (gaps > SESSION_GAP)

df["session_num"] = (
    new_session.groupby(df["visitorid"])
    .cumsum()
    .astype("int32")
)

# Create a globally unique session ID.
df["session_id"] = (
    df.groupby(["visitorid", "session_num"], sort=False)
    .ngroup()
    .astype("int32")
)

print(f"Created {df['session_id'].nunique():,} sessions.")

# -----------------------------------------
# 3. Save all sessionized events
# -----------------------------------------

events_output = OUTPUT_DIR / "sessionized_events.csv"

df.to_csv(events_output, index=False)

print(f"\nSaved: {events_output}")

# -----------------------------------------
# 4. Identify sessions with 2+ events
# -----------------------------------------

print("\nBuilding session sequences...")

session_sizes = df["session_id"].value_counts(sort=False)

eligible_ids = session_sizes[session_sizes >= 2].index

multi_event_df = df[
    df["session_id"].isin(eligible_ids)
]

# -----------------------------------------
# 5. Aggregate item and event sequences
# -----------------------------------------

sessions = multi_event_df.groupby(
    "session_id",
    sort=False
).agg(
    visitorid=("visitorid", "first"),
    session_start=("timestamp", "min"),
    session_end=("timestamp", "max"),
    event_count=("itemid", "size"),
    item_sequence=("itemid", lambda x: " ".join(map(str, x))),
    event_sequence=("event", lambda x: " ".join(x))
).reset_index()

sessions["duration_minutes"] = (
    sessions["session_end"] - sessions["session_start"]
) / 60000

# -----------------------------------------
# 6. Save session dataset
# -----------------------------------------

sessions_output = OUTPUT_DIR / "sessions.csv"

sessions.to_csv(sessions_output, index=False)

# -----------------------------------------
# 7. Final verification
# -----------------------------------------

print("\n" + "=" * 55)
print("PREPROCESSING SUMMARY")
print("=" * 55)

print(f"Total events: {len(df):,}")
print(f"Total sessions: {df['session_id'].nunique():,}")
print(f"Multi-event sessions: {len(sessions):,}")

print(
    "Potential next-item examples:",
    f"{(sessions['event_count'] - 1).sum():,}"
)

print("\nExample session:")
print(sessions.iloc[0].to_string())

print("\nOutput files:")
print(events_output)
print(sessions_output)

print("\nPreprocessing completed successfully.")
