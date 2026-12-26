# SessionSense - Inference Benchmark

## Benchmark configuration

- Device: cuda
- GPU: NVIDIA GeForce GTX 1650
- Test examples available: 48,621
- Benchmark requests: 2,000
- Warm-up requests per model: 100
- Recommendations per request: 20
- Random seed: 42
- Request batch size: 1

Latency includes model inference, history masking, top-K selection, and recommendation output transfer. Dataset loading and model initialization are measured separately.

All models use the same sampled eligible test prefixes. Previously viewed items are excluded using the full session prefix.

## Results

| Model | Mean (ms) | Median (ms) | P95 (ms) | P99 (ms) | Requests/sec | Init (s) | Artifact (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Popularity | 0.0103 | 0.0093 | 0.0130 | 0.0299 | 96663.65 | 0.57 | Rebuilt |
| Item-KNN | 0.2099 | 0.1079 | 0.7176 | 1.3669 | 4765.19 | 6.58 | 21.10 |
| GRU4Rec | 1.6276 | 1.4652 | 2.4396 | 3.0353 | 614.42 | 0.51 | 59.42 |
| SASRec | 2.3950 | 2.2155 | 3.3872 | 4.4233 | 417.54 | 0.42 | 178.40 |

## Methodology

- Single-request inference; batch size = 1.
- Fixed-seed random sample from eligible test prefixes.
- 100 warm-up requests per model, or all available examples if fewer.
- CUDA synchronization before and after timed neural inference.
- Mean, median, P95 and P99 latency are reported.
- Initialization time is not included in inference latency.
- Popularity is rebuilt from training interactions; it has no serialized artifact.

## Interpretation

These results measure single-request inference performance on the recorded hardware. They should not be interpreted as universal latency figures for other machines or deployment environments.