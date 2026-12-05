# Dataset cleaning report

Whitespace was collapsed and trimmed. Original comment text is retained in `text`; the cleaned version is in `clean_text`.

| Language | Initial rows | Missing text | Empty text | Exact duplicate rows removed | Invalid labels | Final rows |
|---|---:|---:|---:|---:|---:|---:|
| en | 2989 | 0 | 0 | 0 | 0 | 2989 |
| it | 2400 | 0 | 0 | 0 | 0 | 2400 |
| nl | 2238 | 0 | 0 | 0 | 0 | 2238 |
| fa | 100 | 0 | 0 | 0 | 0 | 100 |

## Final rows by language and label

| Language | NOT_HATE (0) | HATE (1) | Total |
|---|---:|---:|---:|
| en | 1407 | 1582 | 2989 |
| fa | 53 | 47 | 100 |
| it | 1160 | 1240 | 2400 |
| nl | 1127 | 1111 | 2238 |

## Repeated cleaned comments

- Rows whose cleaned comment repeats within the same language: 2.
- Rows whose cleaned comment appears in multiple languages: 0.
- Repeated comment text was reported, not removed; only exact duplicate source records were removed.

No language-specific Unicode, punctuation, emoji, or casing normalization was performed.
