# ERNIE-5.5 Flash Preview benchmark

API: `http://127.0.0.1:8898`  model: `baidu/ERNIE-5.5-Flash-Preview`  date: 20261210-022937  quick: False  tag: k5-router-prefill

| run | in | C | n | out tok/s | per-stream | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | step (ms) | ITL p99 (ms) | accept % | acc/step | E tokens/step for k=1.. | wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| prefill-1024 | 1025 | 1 | 3 | 22.8 | 23.2 | 635 | 636 | 22.10 | 60.4 | 79.61 | 34.7 | 1.74 | 1.85 2.35 2.62 2.71 2.74 | 4 |
| prefill-4096 | 4097 | 1 | 3 | 11.7 | 11.7 | 2042 | 2075 | 24.11 | 76.2 | 74.80 | 43.2 | 2.16 | 1.90 2.58 2.97 3.13 3.16 | 8 |
| prefill-16384 | | | | FAILED: HTTP 500: <StreamClosed> | | | | | | | | | |
| prefill-32768 | | | | FAILED: HTTP 502: <StreamClosed> | | | | | | | | | |
| prefill-65536 | | | | FAILED: HTTP 502: <StreamClosed> | | | | | | | | | |
| prefill-130000 | | | | FAILED: HTTP 502: <StreamClosed> | | | | | | | | | |
