# Traditional baseline results

Six CPU TF-IDF baselines were fit on the training split and compared on validation data. The highest overall validation macro-F1 selected the candidate evaluated once on the held-out test split. The test split was not used for fitting or model selection.

HATE precision and recall use HATE (label 1) as the positive class. Macro-F1 is the unweighted mean of the per-class F1 scores.

## Validation comparison

| Model | TF-IDF features | Accuracy | HATE precision | HATE recall | Macro-F1 |
|---|---|---:|---:|---:|---:|
| Logistic Regression | Character 3-5-grams | 0.7294 | 0.7367 | 0.7806 | 0.7255 |
| Linear SVM | Character 3-5-grams | 0.7098 | 0.7309 | 0.7367 | 0.7074 |
| Complement Naive Bayes | Character 3-5-grams | 0.6996 | 0.7340 | 0.7006 | 0.6984 |
| Logistic Regression | Word unigrams/bigrams | 0.6953 | 0.7167 | 0.7257 | 0.6927 |
| Complement Naive Bayes | Word unigrams/bigrams | 0.6885 | 0.7329 | 0.6708 | 0.6880 |
| Linear SVM | Word unigrams/bigrams | 0.6834 | 0.7138 | 0.6959 | 0.6817 |

Selected model: `logistic_regression_character` (validation macro-F1 0.7255). Per-language validation scores are reported below; Farsi has 15 validation comments.

## Per-language validation metrics

| Language | Model | Rows | Accuracy | HATE precision | HATE recall | Macro-F1 |
|---|---|---:|---:|---:|---:|---:|
| en | Logistic Regression (character) | 442 | 0.7127 | 0.7094 | 0.7899 | 0.7071 |
| en | Linear SVM (character) | 442 | 0.6968 | 0.7063 | 0.7479 | 0.6932 |
| en | Logistic Regression (word) | 442 | 0.6991 | 0.6952 | 0.7857 | 0.6924 |
| en | Complement Naive Bayes (word) | 442 | 0.6946 | 0.6794 | 0.8193 | 0.6834 |
| en | Linear SVM (word) | 442 | 0.6787 | 0.7000 | 0.7059 | 0.6766 |
| en | Complement Naive Bayes (character) | 442 | 0.6855 | 0.6581 | 0.8655 | 0.6652 |
| fa | Complement Naive Bayes (character) | 15 | 0.8000 | 0.8333 | 0.7143 | 0.7964 |
| fa | Complement Naive Bayes (word) | 15 | 0.6667 | 0.6250 | 0.7143 | 0.6667 |
| fa | Linear SVM (character) | 15 | 0.6667 | 0.6250 | 0.7143 | 0.6667 |
| fa | Logistic Regression (character) | 15 | 0.6000 | 0.5455 | 0.8571 | 0.5833 |
| fa | Linear SVM (word) | 15 | 0.5333 | 0.5000 | 0.7143 | 0.5249 |
| fa | Logistic Regression (word) | 15 | 0.4667 | 0.4545 | 0.7143 | 0.4444 |
| it | Logistic Regression (character) | 375 | 0.7360 | 0.7449 | 0.7487 | 0.7355 |
| it | Linear SVM (character) | 375 | 0.7227 | 0.7407 | 0.7179 | 0.7225 |
| it | Complement Naive Bayes (character) | 375 | 0.7067 | 0.8102 | 0.5692 | 0.7028 |
| it | Linear SVM (word) | 375 | 0.6933 | 0.7174 | 0.6769 | 0.6933 |
| it | Logistic Regression (word) | 375 | 0.6853 | 0.7059 | 0.6769 | 0.6852 |
| it | Complement Naive Bayes (word) | 375 | 0.6827 | 0.7676 | 0.5590 | 0.6794 |
| nl | Logistic Regression (character) | 343 | 0.7493 | 0.7745 | 0.7980 | 0.7416 |
| nl | Logistic Regression (word) | 343 | 0.7114 | 0.7765 | 0.7020 | 0.7085 |
| nl | Linear SVM (character) | 343 | 0.7143 | 0.7577 | 0.7424 | 0.7083 |
| nl | Complement Naive Bayes (character) | 343 | 0.7055 | 0.8170 | 0.6313 | 0.7054 |
| nl | Complement Naive Bayes (word) | 343 | 0.6880 | 0.8095 | 0.6010 | 0.6880 |
| nl | Linear SVM (word) | 343 | 0.6851 | 0.7394 | 0.7020 | 0.6801 |

## Held-out test metrics

| Language | Rows | Accuracy | HATE precision | HATE recall | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| overall | 1147 | 0.7010 | 0.6635 | 0.7681 | 0.7005 |
| en | 423 | 0.7139 | 0.6574 | 0.8250 | 0.7127 |
| fa | 14 | 0.4286 | 0.4167 | 0.8333 | 0.3778 |
| it | 368 | 0.7038 | 0.6881 | 0.7514 | 0.7030 |
| nl | 342 | 0.6930 | 0.6609 | 0.7143 | 0.6929 |

## Held-out test per-class metrics

| Language | Class | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| overall | NOT_HATE | 0.7480 | 0.6387 | 0.6890 | 595 |
| overall | HATE | 0.6635 | 0.7681 | 0.7120 | 552 |
| en | NOT_HATE | 0.7965 | 0.6143 | 0.6937 | 223 |
| en | HATE | 0.6574 | 0.8250 | 0.7317 | 200 |
| fa | NOT_HATE | 0.5000 | 0.1250 | 0.2000 | 8 |
| fa | HATE | 0.4167 | 0.8333 | 0.5556 | 6 |
| it | NOT_HATE | 0.7229 | 0.6557 | 0.6877 | 183 |
| it | HATE | 0.6881 | 0.7514 | 0.7183 | 185 |
| nl | NOT_HATE | 0.7262 | 0.6740 | 0.6991 | 181 |
| nl | HATE | 0.6609 | 0.7143 | 0.6866 | 161 |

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
