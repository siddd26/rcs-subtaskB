# Preprocessing comparison

Examples below are synthetic and illustrative, not copied from the datasets.
Transformations are opt-in; the default configuration preserves the cleaned text.

| Language | Synthetic input | Emoji preserved | Emoji as text | Optional conservative transforms |
|---|---|---|---|---|
| en | u are sooooo kind 😂!!! | u are sooooo kind 😂!!! | u are sooooo kind :face_with_tears_of_joy:!!! | you are soo kind 😂!! |
| it | cmq sei feliceeee 😂!!! | cmq sei feliceeee 😂!!! | cmq sei feliceeee :face_with_tears_of_joy:!!! | comunque sei felicee 😂!! |
| nl | mss, dat is leuuuk 😀!!! | mss, dat is leuuuk 😀!!! | mss, dat is leuuuk :grinning_face:!!! | misschien, dat is leuuk 😀!! |
| fa | من خوشحال شدم 😂!!! | من خوشحال شدم 😂!!! | من خوشحال شدم :face_with_tears_of_joy:!!! | من خوشحال شدم 😂!! |

Emoji sequences are detected with the `emoji` package and are preserved by default. Demojizing is an alternative model-text representation, not a replacement for the source.
Repeated characters and punctuation are unchanged by default; optional reduction is limited to two repeated characters/punctuation marks.
