
### Experiment 155: the read, result (2026-12-27, 11:49 to 11:50 PM, one process below normal priority; `scratch/2026-12-28_pairs_share/read155.py`, `outputs/share155/read.log`, `outputs/csv/share155.csv`)

The pairs' weights times each share, less the same weights at 1.0, before the shrink; below 0 is better:

| share | 1997-2006 | 2007-2016 | 2017-2026 | all 30 | standard error | seasons better |
|---|---|---|---|---|---|---|
| 0.9 | +0.023 | +0.012 | -0.006 | +0.010 | 0.005 | 10 |
| 0.8 | +0.051 | +0.030 | -0.005 | +0.025 | 0.010 | 10 |
| 0.7 | +0.084 | +0.053 | +0.003 | +0.047 | 0.014 | 9 |
| 0.6 | +0.123 | +0.082 | +0.018 | +0.074 | 0.019 | 8 |
| 0.5 | +0.167 | +0.116 | +0.039 | +0.107 | 0.024 | 8 |

**Read:** 0.9 costs under 0.037, so the work goes on. The builds are 0.9, `share155a`, its cost 0.0096 the nearest to 0.01, and
0.8, `share155b`, 0.0251 the nearest to 0.02. The handoff expected the cost to grow with the square of the cut, a sixteenth of
the gain at three quarters; it grows almost in a straight line, since the held-back games want the pairs a little larger than
solved, 1.11 over the 30 seasons: 1.37, 1.16 and 0.86 by era. So a smaller share costs most in 1997-2006 and nothing since
2017. Against `poly152` the room by era is 0.047, 0.042 and 0.023, so 0.8 may leave 1997-2006 no better than today.
