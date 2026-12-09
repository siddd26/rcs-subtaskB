# Preprocessing comparison

Examples below are synthetic and illustrative, not copied from the datasets.
`model_text` uses the configured steps in `configs/preprocessing.yaml`; `text` and `clean_text` keep the source comment unchanged.

Enabled settings: `ftfy_repair`, `unicode_form`, `whitespace_normalization`, `normalize_urls`, `normalize_mentions`, `emoji_mode`, `repeated_character_reduction`, `max_repeated_characters`, `repeated_punctuation_reduction`, `normalize_persian_characters`, `remove_invisible_characters`.

| Language | Synthetic input | Configured `model_text` | Same, emoji preserved | Same, with abbreviation expansion |
|---|---|---|---|---|
| en | u are sooooo kind 😂😂😂!!!! … www.example.com | u are soo kind :face with tears of joy: :face with tears of joy: !! ... <URL> | u are soo kind 😂😂!! ... <URL> | you are soo kind :face with tears of joy: :face with tears of joy: !! ... <URL> |
| it | cmq sei feliceeee 🏳️‍🌈!!! | cmq sei felicee :rainbow flag: !! | cmq sei felicee 🏳🌈!! | comunque sei felicee :rainbow flag: !! |
| nl | mss, dat is leuuuk 🤮🤮..... | mss, dat is leuuk :face vomiting: :face vomiting: ... | mss, dat is leuuk 🤮🤮... | misschien, dat is leuuk :face vomiting: :face vomiting: ... |
| fa | من خوشحال شدم يك‌ها 😂!!! | من خوشحال شدم یک‌ها :face with tears of joy: !! | من خوشحال شدم یک‌ها 😂!! | من خوشحال شدم یک‌ها :face with tears of joy: !! |

Emoji sequences become English names (e.g. ` :rainbow flag: `) so the tokenizer sees words and all languages share the same emoji representation. Elongated letters and repeated emoji are cut to two, `!!!!` to `!!`, and long dot runs to `...`; digits are never shortened. Persian ZWNJ is kept. Abbreviation expansion and spelling substitution stay disabled.
