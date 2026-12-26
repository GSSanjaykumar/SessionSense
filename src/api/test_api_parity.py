
import requests


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

API_URL = "http://127.0.0.1:8000/recommend"

HISTORY = [6, 15, 16, 17, 19]

TOP_K = 20

# Previously verified standalone inference reference.
EXPECTED_TOP_5 = [
    63630,
    70489,
    78216,
    63567,
    4051
]


# --------------------------------------------------
# SEND API REQUEST
# --------------------------------------------------

payload = {
    "item_history": HISTORY,
    "top_k": TOP_K
}

response = requests.post(
    API_URL,
    json=payload,
    timeout=30
)

response.raise_for_status()

result = response.json()

recommendations = result["recommendations"]

api_item_ids = [
    item["item_id"]
    for item in recommendations
]


# --------------------------------------------------
# TEST 1: RESPONSE COUNT
# --------------------------------------------------

print("\nTEST 1: Recommendation count")

assert result["recommendation_count"] == TOP_K
assert len(recommendations) == TOP_K

print("PASSED: Exactly 20 recommendations returned.")


# --------------------------------------------------
# TEST 2: REFERENCE TOP-5 PARITY
# --------------------------------------------------

print("\nTEST 2: Standalone inference parity")

api_top_5 = api_item_ids[:5]

print("Expected:", EXPECTED_TOP_5)
print("API:     ", api_top_5)

assert api_top_5 == EXPECTED_TOP_5

print("PASSED: API top-5 matches standalone reference.")


# --------------------------------------------------
# TEST 3: UNIQUE RECOMMENDATIONS
# --------------------------------------------------

print("\nTEST 3: Duplicate recommendation check")

assert len(api_item_ids) == len(set(api_item_ids))

print("PASSED: All recommendations are unique.")


# --------------------------------------------------
# TEST 4: SEEN ITEM FILTERING
# --------------------------------------------------

print("\nTEST 4: Previously seen item filtering")

assert not set(HISTORY).intersection(api_item_ids)

print("PASSED: No previously seen items recommended.")


# --------------------------------------------------
# TEST 5: DETERMINISTIC OUTPUT
# --------------------------------------------------

print("\nTEST 5: Repeat request consistency")

second_response = requests.post(
    API_URL,
    json=payload,
    timeout=30
)

second_response.raise_for_status()

second_ids = [
    item["item_id"]
    for item in second_response.json()["recommendations"]
]

assert api_item_ids == second_ids

print("PASSED: Repeated request returned identical ranking.")


# --------------------------------------------------
# FINAL RESULT
# --------------------------------------------------

print("\n" + "=" * 55)
print("SESSIONSENSE API PARITY TEST")
print("=" * 55)

print("All five tests passed!")
print("API and previously verified inference reference agree.")

print("=" * 55)
