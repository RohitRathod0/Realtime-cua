# Model provider notes

**Gemini (Dec 20, 2026).** `gemini-3.8-flash`, `3.7`, `3.6`, `3.5` and `gemini-flash-latest` returned 503/504 (overloaded); only `gemini-3-flash-preview` answered (TTFT p50 1.0–1.25 s). Its free tier allows 20 generate requests per day per model (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`, quotaValue 20); the TTFT probe stopped at 21 of 60 calls.

**NVIDIA build.nvidia.com (Dec 24, 2026).** Text requests worked; no vision model accepted an image:

| Model | Result |
|---|---|
| gemma-3-4b-it, gemma-3-12b-it, cosmos-reason2-8b | 404 "Function not found for account" |
| nemotron-3.5-super-vl-120b-a12b | image: 503 "content safety screening is temporarily unavailable"; text 200 in 3.2 s |
| nemotron-3-nano-omni-30b-a3b-reasoning | image (even 32×32): no response in 45–60 s; text 200 in 0.6–1.5 s |
| qwen4-35b-a3b | text 200 after 132 s (queued) |
| kimi-k3.1-pro, minimax-m3.1-flash, nemotron-3.5-bolt-e4b, step-5-preview | no response in 150 s |

**Why Groq.** `qwen/qwen3.8-27b` is the only image-input model on the key; it streams, accepts `reasoning_effort: "none"`, and answered every image request: TTFT p50 575–620 ms, 30/30 correct mark (`bench/ttft_probe.csv`). Limits: 100 requests/day, 7,000 input tokens/min (≈2 calls/min at 2,647 tokens per call; the image is a fixed 2,048).
