# Dataset split report

Splits are grouped by source title/description and identical cleaned comments, then stratified by language and binary label.

| Split | Rows | Percent |
|---|---:|---:|
| train | 5405 | 69.95% |
| validation | 1175 | 15.21% |
| test | 1147 | 14.84% |

## Rows by split, language, and label

| Split | Language | NOT_HATE (0) | HATE (1) | Total |
|---|---|---:|---:|---:|
| train | en | 980 | 1144 | 2124 |
| train | fa | 37 | 34 | 71 |
| train | it | 797 | 860 | 1657 |
| train | nl | 801 | 752 | 1553 |
| validation | en | 204 | 238 | 442 |
| validation | fa | 8 | 7 | 15 |
| validation | it | 180 | 195 | 375 |
| validation | nl | 145 | 198 | 343 |
| test | en | 223 | 200 | 423 |
| test | fa | 8 | 6 | 14 |
| test | it | 183 | 185 | 368 |
| test | nl | 181 | 161 | 342 |

Farsi test size is 14 rows, including 6 HATE examples; this is too small for a statistically reliable Farsi-only performance estimate.
