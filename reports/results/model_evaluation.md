# Traditional baseline results

Six CPU TF-IDF baselines were fit on the training split and compared on validation data. Macro-F1 is the primary comparison metric and model selection criterion; accuracy and class-specific metrics are supporting measures. The highest overall validation macro-F1 selected the candidate evaluated once on the held-out test split. The test split was not used for fitting or model selection.

HATE precision, recall, and F1 use HATE (label 1) as the positive class. Macro-F1 is the unweighted mean of the NOT_HATE and HATE F1 scores.

## Validation comparison

| Model | TF-IDF features | Macro-F1 | Accuracy | HATE precision | HATE recall |
|---|---|---:|---:|---:|---:|
| Logistic Regression | Character 3-5-grams | 0.7255 | 0.7294 | 0.7367 | 0.7806 |
| Linear SVM | Character 3-5-grams | 0.7074 | 0.7098 | 0.7309 | 0.7367 |
| Complement Naive Bayes | Character 3-5-grams | 0.6984 | 0.6996 | 0.7340 | 0.7006 |
| Logistic Regression | Word unigrams/bigrams | 0.6927 | 0.6953 | 0.7167 | 0.7257 |
| Complement Naive Bayes | Word unigrams/bigrams | 0.6880 | 0.6885 | 0.7329 | 0.6708 |
| Linear SVM | Word unigrams/bigrams | 0.6817 | 0.6834 | 0.7138 | 0.6959 |

Selected model: `logistic_regression_character` (validation macro-F1 0.7255). Per-language validation scores are reported below; Farsi has 15 validation comments.

## Per-language validation metrics

| Language | Model | Rows | Macro-F1 | NOT_HATE F1 | HATE F1 | Accuracy | HATE precision | HATE recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| en | Logistic Regression (character) | 442 | 0.7071 | 0.6667 | 0.7475 | 0.7127 | 0.7094 | 0.7899 |
| en | Linear SVM (character) | 442 | 0.6932 | 0.6599 | 0.7265 | 0.6968 | 0.7063 | 0.7479 |
| en | Logistic Regression (word) | 442 | 0.6924 | 0.6472 | 0.7377 | 0.6991 | 0.6952 | 0.7857 |
| en | Complement Naive Bayes (word) | 442 | 0.6834 | 0.6240 | 0.7429 | 0.6946 | 0.6794 | 0.8193 |
| en | Linear SVM (word) | 442 | 0.6766 | 0.6502 | 0.7029 | 0.6787 | 0.7000 | 0.7059 |
| en | Complement Naive Bayes (character) | 442 | 0.6652 | 0.5826 | 0.7477 | 0.6855 | 0.6581 | 0.8655 |
| fa | Complement Naive Bayes (character) | 15 | 0.7964 | 0.8235 | 0.7692 | 0.8000 | 0.8333 | 0.7143 |
| fa | Complement Naive Bayes (word) | 15 | 0.6667 | 0.6667 | 0.6667 | 0.6667 | 0.6250 | 0.7143 |
| fa | Linear SVM (character) | 15 | 0.6667 | 0.6667 | 0.6667 | 0.6667 | 0.6250 | 0.7143 |
| fa | Logistic Regression (character) | 15 | 0.5833 | 0.5000 | 0.6667 | 0.6000 | 0.5455 | 0.8571 |
| fa | Linear SVM (word) | 15 | 0.5249 | 0.4615 | 0.5882 | 0.5333 | 0.5000 | 0.7143 |
| fa | Logistic Regression (word) | 15 | 0.4444 | 0.3333 | 0.5556 | 0.4667 | 0.4545 | 0.7143 |
| it | Logistic Regression (character) | 375 | 0.7355 | 0.7242 | 0.7468 | 0.7360 | 0.7449 | 0.7487 |
| it | Linear SVM (character) | 375 | 0.7225 | 0.7158 | 0.7292 | 0.7227 | 0.7407 | 0.7179 |
| it | Complement Naive Bayes (character) | 375 | 0.7028 | 0.7368 | 0.6687 | 0.7067 | 0.8102 | 0.5692 |
| it | Linear SVM (word) | 375 | 0.6933 | 0.6900 | 0.6966 | 0.6933 | 0.7174 | 0.6769 |
| it | Logistic Regression (word) | 375 | 0.6852 | 0.6793 | 0.6911 | 0.6853 | 0.7059 | 0.6769 |
| it | Complement Naive Bayes (word) | 375 | 0.6794 | 0.7119 | 0.6469 | 0.6827 | 0.7676 | 0.5590 |
| nl | Logistic Regression (character) | 343 | 0.7416 | 0.6972 | 0.7861 | 0.7493 | 0.7745 | 0.7980 |
| nl | Logistic Regression (word) | 343 | 0.7085 | 0.6796 | 0.7374 | 0.7114 | 0.7765 | 0.7020 |
| nl | Linear SVM (character) | 343 | 0.7083 | 0.6667 | 0.7500 | 0.7143 | 0.7577 | 0.7424 |
| nl | Complement Naive Bayes (character) | 343 | 0.7054 | 0.6985 | 0.7123 | 0.7055 | 0.8170 | 0.6313 |
| nl | Complement Naive Bayes (word) | 343 | 0.6880 | 0.6862 | 0.6899 | 0.6880 | 0.8095 | 0.6010 |
| nl | Linear SVM (word) | 343 | 0.6801 | 0.6400 | 0.7202 | 0.6851 | 0.7394 | 0.7020 |

## Held-out test metrics

| Language | Rows | Macro-F1 | Accuracy | HATE precision | HATE recall |
|---|---:|---:|---:|---:|---:|
| overall | 1147 | 0.7005 | 0.7010 | 0.6635 | 0.7681 |
| en | 423 | 0.7127 | 0.7139 | 0.6574 | 0.8250 |
| fa | 14 | 0.3778 | 0.4286 | 0.4167 | 0.8333 |
| it | 368 | 0.7030 | 0.7038 | 0.6881 | 0.7514 |
| nl | 342 | 0.6929 | 0.6930 | 0.6609 | 0.7143 |

## Held-out test per-class metrics

| Language | Class | F1 | Precision | Recall | Support |
|---|---|---:|---:|---:|---:|
| overall | NOT_HATE | 0.6890 | 0.7480 | 0.6387 | 595 |
| overall | HATE | 0.7120 | 0.6635 | 0.7681 | 552 |
| en | NOT_HATE | 0.6937 | 0.7965 | 0.6143 | 223 |
| en | HATE | 0.7317 | 0.6574 | 0.8250 | 200 |
| fa | NOT_HATE | 0.2000 | 0.5000 | 0.1250 | 8 |
| fa | HATE | 0.5556 | 0.4167 | 0.8333 | 6 |
| it | NOT_HATE | 0.6877 | 0.7229 | 0.6557 | 183 |
| it | HATE | 0.7183 | 0.6881 | 0.7514 | 185 |
| nl | NOT_HATE | 0.6991 | 0.7262 | 0.6740 | 181 |
| nl | HATE | 0.6866 | 0.6609 | 0.7143 | 161 |

## Held-out test confusion matrices

Rows are true labels and columns are predicted labels, ordered NOT_HATE then HATE.

| Language | True negatives | False positives | False negatives | True positives |
|---|---:|---:|---:|---:|
| overall | 380 | 215 | 128 | 424 |
| en | 137 | 86 | 35 | 165 |
| fa | 1 | 7 | 1 | 5 |
| it | 120 | 63 | 46 | 139 |
| nl | 122 | 59 | 46 | 115 |

## Interpretation and limitations

The overall test set contains 1147 comments.
The Farsi test subset has only 14 comments (8 NOT_HATE and 6 HATE); its score is highly uncertain and is not reliable standalone evidence of Farsi performance.

These results describe this dataset partition and do not establish generalization to other datasets or sarcasm detection as a capability. Sarcasm, irony, emoji, informal spelling, abbreviations, and indirect hate speech remain appropriate targets for qualitative error review.
