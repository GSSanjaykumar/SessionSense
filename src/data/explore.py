
import pandas as pd

# Load the events dataset
DATA_PATH = "data/raw/events.csv"
df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("1. DATASET OVERVIEW")
print("=" * 60)

print(f"Total events: {len(df):,}")
print(f"Unique visitors: {df['visitorid'].nunique():,}")
print(f"Unique items: {df['itemid'].nunique():,}")
print(f"Unique event types: {df['event'].nunique()}")

print("\n" + "=" * 60)
print("2. EVENT DISTRIBUTION")
print("=" * 60)

event_counts = df["event"].value_counts()
event_percentages = df["event"].value_counts(normalize=True) * 100

event_summary = pd.DataFrame({
    "count": event_counts,
    "percentage": event_percentages.round(2)
})

print(event_summary)

print("\n" + "=" * 60)
print("3. TIME RANGE")
print("=" * 60)

timestamps = pd.to_datetime(
    df["timestamp"],
    unit="ms",
    utc=True
)

print("First event:", timestamps.min())
print("Last event: ", timestamps.max())
print("Duration:   ", timestamps.max() - timestamps.min())

print("\n" + "=" * 60)
print("4. DATA QUALITY")
print("=" * 60)

print("Missing values:")
print(df.isnull().sum())

print("\nExact duplicate rows:", df.duplicated().sum())

print("\nDuplicate interactions using timestamp, visitor, event and item:")
print(
    df.duplicated(
        subset=["timestamp", "visitorid", "event", "itemid"]
    ).sum()
)

print("\n" + "=" * 60)
print("5. INTERACTIONS PER VISITOR")
print("=" * 60)

visitor_activity = df.groupby("visitorid").size()

print(visitor_activity.describe().round(2))

print("\nMost active visitors:")
print(visitor_activity.nlargest(10))

print("\n" + "=" * 60)
print("6. MOST INTERACTED ITEMS")
print("=" * 60)

print(df["itemid"].value_counts().head(10))

print("\nEDA completed.")
