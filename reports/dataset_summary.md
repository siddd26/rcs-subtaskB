# Exploratory data analysis report

All statistics below are computed from the current preprocessed dataset. Vocabulary lists are kept separate by language.

- Rows: 7727
- Columns: text, clean_text, label, language, source_dataset, source_id, model_text
- Unique cleaned comments: 7726
- Exact duplicate rows: 0
- Repeated comment rows: 1
- Cross-language repeated-comment rows: 0
- Repeated-comment rows with conflicting labels: 0
- Comments shorter than 3 characters: 0
- 99th-percentile length threshold: 950.2 characters
- Rows above that threshold: 78

## Language distribution

| Language | Rows | Percent |
|---|---:|---:|
| en | 2989 | 38.68% |
| fa | 100 | 1.29% |
| it | 2400 | 31.06% |
| nl | 2238 | 28.96% |

## Overall label distribution

| Label | Rows | Percent |
|---|---:|---:|
| 0 | 3747 | 48.49% |
| 1 | 1857 | 24.03% |
| 2 | 2123 | 27.48% |

## Missing values by column

| Column | Missing |
|---|---:|
| text | 0 |
| clean_text | 0 |
| label | 0 |
| language | 0 |
| source_dataset | 0 |
| source_id | 0 |
| model_text | 0 |

## Label counts by language

| Language | Label | Rows | Percent within language |
|---|---|---:|---:|
| en | 0 | 1407 | 47.07% |
| en | 1 | 772 | 25.83% |
| en | 2 | 810 | 27.10% |
| fa | 0 | 53 | 53.00% |
| fa | 1 | 17 | 17.00% |
| fa | 2 | 30 | 30.00% |
| it | 0 | 1160 | 48.33% |
| it | 1 | 581 | 24.21% |
| it | 2 | 659 | 27.46% |
| nl | 0 | 1127 | 50.36% |
| nl | 1 | 487 | 21.76% |
| nl | 2 | 624 | 27.88% |

## Text length statistics

### Characters by language

| Language | Mean | Median | Min | Max |
|---|---:|---:|---:|---:|
| en | 160.47 | 91.00 | 4 | 3477 |
| fa | 122.98 | 89.50 | 12 | 490 |
| it | 146.14 | 86.00 | 6 | 2082 |
| nl | 139.39 | 84.00 | 4 | 2279 |

### Characters by label

| Label | Mean | Median | Min | Max |
|---|---:|---:|---:|---:|
| 0 | 157.81 | 91.00 | 4 | 3477 |
| 1 | 122.27 | 72.00 | 4 | 1961 |
| 2 | 158.38 | 95.00 | 4 | 2314 |

### Words by language

| Language | Mean | Median | Min | Max |
|---|---:|---:|---:|---:|
| en | 29.92 | 17.00 | 1 | 505 |
| fa | 23.75 | 18.00 | 3 | 91 |
| it | 24.98 | 15.00 | 1 | 346 |
| nl | 25.17 | 15.00 | 1 | 403 |

### Lengths by language and label

| Language | Label | Mean characters | Median characters |
|---|---|---:|---:|
| en | 0 | 172.99 | 95.00 |
| en | 1 | 126.45 | 74.00 |
| en | 2 | 171.15 | 101.00 |
| fa | 0 | 136.70 | 92.00 |
| fa | 1 | 96.76 | 89.00 |
| fa | 2 | 113.60 | 85.50 |
| it | 0 | 162.19 | 98.00 |
| it | 1 | 116.04 | 71.00 |
| it | 2 | 144.41 | 87.00 |
| nl | 0 | 135.36 | 84.00 |
| nl | 1 | 123.97 | 71.00 |
| nl | 2 | 158.71 | 96.00 |

## Most frequent terms by language

- `en`: `the` (3048), `to` (2460), `and` (2221), `a` (2136), `is` (1725), `you` (1460), `i` (1403), `of` (1385), `in` (1225), `it` (1173)
- `fa`: `و` (77), `که` (47), `به` (43), `این` (43), `از` (39), `در` (26), `می` (24), `هم` (22), `با` (20), `شما` (18)
- `it`: `che` (1835), `e` (1647), `di` (1496), `non` (1470), `la` (1096), `è` (1002), `a` (913), `il` (864), `un` (827), `per` (688)
- `nl`: `een` (1413), `dat` (1322), `en` (1315), `je` (1280), `de` (1253), `het` (1246), `is` (1155), `ik` (1065), `niet` (969), `zijn` (835)

## Most frequent terms by language and label

- `en`, label `0`: `the` (1527), `to` (1243), `and` (1158), `a` (1010), `i` (904), `is` (795), `of` (712), `you` (663), `in` (620), `it` (608)
- `en`, label `1`: `the` (666), `to` (538), `a` (406), `and` (403), `is` (366), `you` (336), `in` (251), `of` (250), `i` (243), `it` (239)
- `en`, label `2`: `the` (855), `a` (720), `to` (679), `and` (660), `is` (564), `you` (461), `of` (423), `in` (354), `that` (338), `it` (326)
- `fa`, label `0`: `و` (49), `به` (28), `که` (27), `این` (25), `از` (24), `در` (17), `می` (16), `را` (11), `ایران` (9), `با` (9)
- `fa`, label `1`: `که` (9), `و` (9), `شما` (4), `به` (4), `با` (4), `این` (4), `کنید` (4), `هم` (3), `خاک` (3), `از` (3)
- `fa`, label `2`: `و` (19), `این` (14), `از` (12), `که` (11), `هم` (11), `به` (11), `یه` (9), `شما` (9), `می` (8), `رو` (8)
- `it`, label `0`: `che` (1060), `e` (886), `di` (788), `non` (761), `la` (576), `è` (556), `a` (472), `il` (452), `un` (429), `per` (378)
- `it`, label `1`: `che` (318), `di` (305), `non` (301), `e` (289), `la` (214), `un` (194), `a` (192), `è` (182), `il` (162), `ma` (157)
- `it`, label `2`: `e` (472), `che` (457), `non` (408), `di` (403), `la` (306), `è` (264), `il` (250), `a` (249), `ma` (212), `un` (204)
- `nl`, label `0`: `dat` (695), `ik` (647), `het` (637), `een` (630), `je` (630), `en` (623), `de` (566), `is` (562), `niet` (493), `zijn` (456)
- `nl`, label `1`: `de` (284), `het` (258), `dat` (256), `een` (251), `en` (239), `je` (235), `is` (222), `niet` (191), `ik` (185), `in` (157)
- `nl`, label `2`: `een` (532), `en` (453), `je` (415), `de` (403), `is` (371), `dat` (371), `het` (351), `niet` (285), `zijn` (241), `ik` (233)

## Data-quality and sarcasm-review indicators

| Indicator | Rows |
|---|---:|
| repeated_punctuation | 322 |
| repeated_characters | 127 |
| emoji_heavy | 634 |

These indicators only identify candidates for manual review; they do not classify comments as sarcastic.
