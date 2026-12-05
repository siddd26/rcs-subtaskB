# Initial dataset inspection

Generated from the configured source files. Raw data was not modified.

| Language | Rows | Missing text | Duplicate rows | Repeated text rows |
|---|---:|---:|---:|---:|
| en | 2989 | 0 | 0 | 0 |
| it | 2400 | 0 | 0 | 1 |
| nl | 2238 | 0 | 0 | 0 |
| fa | 100 | 0 | 0 | 0 |

## Source label counts

- `en`: `no`: 1407, `yes_explicit`: 810, `yes_implicit`: 772
- `it`: `no`: 1160, `yes_explicit`: 659, `yes_implicit`: 581
- `nl`: `no`: 1127, `yes_explicit`: 624, `yes_implicit`: 487
- `fa`: `no`: 53, `yes_explicit`: 30, `yes_implicit`: 17

## Binary label counts after configured mapping

| Label | Count |
|---|---:|
| `NOT_HATE` (0) | 3747 |
| `HATE` (1) | 3980 |

## Source schemas

- `en`: `StereoQueerEval_id` (object), `yt_title` (object), `yt_description` (object), `yt_comment` (object), `stereotype` (object), `hate_speech` (object), `target` (object)
- `it`: `StereoQueerEval_id` (object), `yt_title` (object), `yt_description` (object), `yt_comment` (object), `stereotype` (object), `hate_speech` (object), `target` (object)
- `nl`: `StereoQueerEval_id` (object), `yt_title` (object), `yt_description` (object), `yt_comment` (object), `stereotype` (object), `hate_speech` (object), `target` (object)
- `fa`: `StereoQueerEval_id` (object), `yt_title` (object), `yt_description` (object), `yt_comment` (object), `stereotype` (object), `hate_speech` (object), `target` (object)
