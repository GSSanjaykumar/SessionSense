
import requests

from src.inference.hybrid_recommender import HybridRecommender


API_URL = "http://127.0.0.1:8000/recommend"

HISTORY = [6, 15, 16, 17, 19]
TOP_K = 20


def main():

    print("\n" + "=" * 55)
    print("SESSIONSENSE API INTEGRATION CHECK")
    print("=" * 55)

    # 1. Generate recommendations directly.
    print("\nTEST 1: Direct inference")

    recommender = HybridRecommender()

    direct_results = recommender.recommend(
        item_history=HISTORY,
        top_k=TOP_K
    )

    direct_ids = [
        item["item_id"]
        for item in direct_results
    ]

    print("Direct inference returned:", len(direct_ids))

    assert len(direct_ids) == TOP_K

    print("PASSED")

    # 2. Request recommendations through FastAPI.
    print("\nTEST 2: API response")

    response = requests.post(
        API_URL,
        json={
            "item_history": HISTORY,
            "top_k": TOP_K
        },
        timeout=30
    )

    response.raise_for_status()

    result = response.json()

    api_results = result["recommendations"]

    api_ids = [
        item["item_id"]
        for item in api_results
    ]

    assert result["recommendation_count"] == TOP_K
    assert len(api_ids) == TOP_K

    print("PASSED")

    # 3. Compare both inference paths.
    print("\nTEST 3: Direct/API parity")

    print("Direct:", direct_ids[:5])
    print("API:   ", api_ids[:5])

    assert direct_ids == api_ids

    print("PASSED: All 20 recommendations match.")

    # 4. Check uniqueness.
    print("\nTEST 4: Duplicate filtering")

    assert len(api_ids) == len(set(api_ids))

    print("PASSED")

    # 5. Check previously seen items.
    print("\nTEST 5: Seen-item filtering")

    assert not set(HISTORY).intersection(api_ids)

    print("PASSED")

    # 6. Check deterministic output.
    print("\nTEST 6: Repeat request consistency")

    second_response = requests.post(
        API_URL,
        json={
            "item_history": HISTORY,
            "top_k": TOP_K
        },
        timeout=30
    )

    second_response.raise_for_status()

    second_ids = [
        item["item_id"]
        for item in second_response.json()["recommendations"]
    ]

    assert api_ids == second_ids

    print("PASSED")

    print("\n" + "=" * 55)
    print("ALL SIX INTEGRATION CHECKS PASSED!")
    print("=" * 55)


if __name__ == "__main__":
    main()
