# Speed

- Device: cpu
- Sentences timed: 200 (real Wikipedia sentences)
- Analyzer: 6.4 sentences/s (batch size 32)
- LaBSE: 45.7 sentences/s

Projected run times at the FULL sizes (analysis is cached on disk, so
a rerun is much faster):

| script | projected hours |
|---|---|
| 01_build_whitelist | 2.2 |
| 02_collect_sources | 2.2 |
| 05_filter_pairs | 3.0 |
