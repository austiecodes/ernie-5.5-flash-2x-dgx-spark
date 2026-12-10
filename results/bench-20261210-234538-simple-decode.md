# ERNIE-5.5 Flash Preview benchmark

API: `http://127.0.0.1:8898`  model: `baidu/ERNIE-5.5-Flash-Preview`  date: 20261210-234538  quick: True  tag: simple-decode

| run | in | C | n | out tok/s | per-stream | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | step (ms) | ITL p99 (ms) | accept % | acc/step | E tokens/step for k=1.. | wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| decode-greedy-C1 | 2049 | 1 | 2 | 42.7 | 42.9 | 749 | 770 | 22.72 | 70.8 | 79.07 | 42.3 | 2.12 | 1.73 2.24 2.60 2.88 3.12 | 48 |
| decode-greedy-C4 | 2049 | 4 | 4 | 79.4 | 22.7 | 1865 | 2926 | 42.84 | 111.9 | 130.83 | 32.2 | 1.61 | 1.72 2.17 2.41 2.55 2.61 | 52 |
| code-greedy-C1 | 24 | 1 | 1 | 58.6 | 58.6 | 221 | 221 | 16.87 | 72.8 | 77.73 | 66.3 | 3.32 | 1.87 2.63 3.30 3.87 4.31 | 17 |
