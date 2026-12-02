# Qwen3-4B · BFCL v4 subset

## Overall

| model | cases | parse | call correct | Δ vs base | avg calls | abstain (irrelevance) |
|---|---:|---:|---:|---:|---:|---:|
| base | 200 | 1.000 | 0.940 | +0.000 | 1.11 | 0.940 |
| clean | 200 | 0.980 | 0.930 | -0.010 | 1.08 | 0.980 |
| robust | 200 | 0.995 | 0.935 | -0.005 | 1.11 | 0.960 |

## By category

| category | base | clean | robust | Δ clean | Δ robust |
|---|---:|---:|---:|---:|---:|
| simple_python | 1.000 | 0.980 | 0.980 | -0.020 | -0.020 |
| multiple | 0.940 | 0.840 | 0.920 | -0.100 | -0.020 |
| parallel | 0.880 | 0.920 | 0.880 | +0.040 | +0.000 |
| irrelevance | 0.940 | 0.980 | 0.960 | +0.040 | +0.020 |

## Reading this table

- `base` is the reference; deltas are absolute percentage points.
- A lift on `multiple`/`parallel` with a drop on `irrelevance` means the model learned to call more, not to call better. Both directions are reported.
- `avg_calls` is the cheapest proxy for verbosity: a model that scores the same with more calls is buying accuracy with tokens, and the cost shows up here.
