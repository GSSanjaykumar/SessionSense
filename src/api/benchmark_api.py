
import time
import statistics

import requests


API_URL = "http://127.0.0.1:8000/recommend"

PAYLOAD = {
    "item_history": [6, 15, 16, 17, 19],
    "top_k": 20
}

WARMUP_REQUESTS = 20
BENCHMARK_REQUESTS = 200


def send_request():

    start = time.perf_counter()

    response = requests.post(
        API_URL,
        json=PAYLOAD,
        timeout=30
    )

    elapsed = (time.perf_counter() - start) * 1000

    response.raise_for_status()

    return elapsed


print("=" * 55)
print("SESSIONSENSE API LATENCY BENCHMARK")
print("=" * 55)

print("\nWarming up API...")

for _ in range(WARMUP_REQUESTS):
    send_request()

print("Warmup complete.")

latencies = []

print("\nRunning benchmark...")

for i in range(BENCHMARK_REQUESTS):

    latency = send_request()
    latencies.append(latency)

    if (i + 1) % 50 == 0:
        print(f"Completed: {i + 1}/{BENCHMARK_REQUESTS}")


latencies.sort()

mean_latency = statistics.mean(latencies)
median_latency = statistics.median(latencies)

p95 = latencies[int(0.95 * len(latencies)) - 1]
p99 = latencies[int(0.99 * len(latencies)) - 1]

throughput = 1000 / mean_latency


print("\n" + "=" * 55)
print("BENCHMARK RESULTS")
print("=" * 55)

print(f"Requests:       {BENCHMARK_REQUESTS}")
print(f"Mean latency:   {mean_latency:.3f} ms")
print(f"Median latency: {median_latency:.3f} ms")
print(f"P95 latency:    {p95:.3f} ms")
print(f"P99 latency:    {p99:.3f} ms")
print(f"Min latency:    {min(latencies):.3f} ms")
print(f"Max latency:    {max(latencies):.3f} ms")
print(f"Approx. sequential throughput: {throughput:.2f} req/sec")

print("=" * 55)
