# Dataset split report

Splits are grouped by source title/description and identical cleaned comments, then stratified by language and hate / not-hate (the full class label is too sparse for Farsi). Labels: 0 NOT_HATE, 1 IMPLICIT_HATE, 2 EXPLICIT_HATE.

| Split | Rows | Percent |
|---|---:|---:|
| train | 5405 | 69.95% |
| validation | 1175 | 15.21% |
| test | 1147 | 14.84% |

## Rows by split, language, and label

| Split | Language | NOT_HATE (0) | IMPLICIT_HATE (1) | EXPLICIT_HATE (2) | Total |
|---|---|---:|---:|---:|---:|
| train | en | 980 | 565 | 579 | 2124 |
| train | fa | 37 | 9 | 25 | 71 |
| train | it | 797 | 394 | 466 | 1657 |
| train | nl | 801 | 338 | 414 | 1553 |
| validation | en | 204 | 113 | 125 | 442 |
| validation | fa | 8 | 4 | 3 | 15 |
| validation | it | 180 | 100 | 95 | 375 |
| validation | nl | 145 | 82 | 116 | 343 |
| test | en | 223 | 94 | 106 | 423 |
| test | fa | 8 | 4 | 2 | 14 |
| test | it | 183 | 87 | 98 | 368 |
| test | nl | 181 | 67 | 94 | 342 |

Farsi test size is 14 rows, including 6 hateful examples; this is too small for a statistically reliable Farsi-only performance estimate.
