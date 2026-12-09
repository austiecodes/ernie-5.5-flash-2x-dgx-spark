# ERNIE-5.5 Flash Preview benchmark

API: `http://127.0.0.1:8898`  model: `baidu/ERNIE-5.5-Flash-Preview`  date: 20261210-025654  quick: False  tag: k5-router-nobreak

| run | in | C | n | out tok/s | per-stream | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | step (ms) | ITL p99 (ms) | accept % | acc/step | E tokens/step for k=1.. | wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| needle-32768 | 32893 | 1 | 1 | | | 16236 | | | | | | | | 20 | found 3/3 |
| needle-65536 | 65663 | 1 | 1 | | | 33185 | | | | | | | | 37 | found 3/3 |
| needle-130000 | 130127 | 1 | 1 | | | 69468 | | | | | | | | 73 | found 3/3 |
