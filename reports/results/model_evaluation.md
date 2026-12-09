# Traditional baseline results (Subtask B, multiclass)

Six CPU TF-IDF baselines were fit on the training split and compared on validation data. Macro-F1 is the primary comparison metric and model selection criterion; accuracy and class-specific metrics are supporting measures. The highest overall validation macro-F1 selected the candidate evaluated once on the held-out test split. The test split was not used for fitting or model selection.

Classes: 0 NOT_HATE, 1 IMPLICIT_HATE, 2 EXPLICIT_HATE. Macro-F1, macro precision and macro recall are unweighted means over the classes.

## Validation comparison

| Model | TF-IDF features | Macro-F1 | Accuracy | Macro precision | Macro recall |
|---|---|---:|---:|---:|---:|
| Linear SVM | Character 3-5-grams | 0.5036 | 0.5651 | 0.5185 | 0.5063 |
| Linear SVM | Word unigrams/bigrams | 0.4822 | 0.5438 | 0.4997 | 0.4852 |
| Complement Naive Bayes | Word unigrams/bigrams | 0.4788 | 0.5438 | 0.4993 | 0.4830 |
| Logistic Regression | Character 3-5-grams | 0.4695 | 0.5651 | 0.5476 | 0.4828 |
| Logistic Regression | Word unigrams/bigrams | 0.4463 | 0.5455 | 0.5217 | 0.4627 |
| Complement Naive Bayes | Character 3-5-grams | 0.3939 | 0.5226 | 0.5185 | 0.4265 |

Selected model: `linear_svm_character` (validation macro-F1 0.5036). Per-language validation scores are reported below; Farsi has 15 validation comments.

## Per-language validation metrics

| Language | Model | Rows | Macro-F1 | NOT_HATE F1 | IMPLICIT_HATE F1 | EXPLICIT_HATE F1 | Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| en | Linear SVM (character) | 442 | 0.5200 | 0.7100 | 0.3523 | 0.4978 | 0.5769 |
| en | Logistic Regression (character) | 442 | 0.5130 | 0.7209 | 0.3133 | 0.5050 | 0.5950 |
| en | Complement Naive Bayes (word) | 442 | 0.4921 | 0.6851 | 0.3131 | 0.4781 | 0.5430 |
| en | Linear SVM (word) | 442 | 0.4764 | 0.6979 | 0.2995 | 0.4317 | 0.5452 |
| en | Logistic Regression (word) | 442 | 0.4671 | 0.6942 | 0.2581 | 0.4490 | 0.5633 |
| en | Complement Naive Bayes (character) | 442 | 0.4509 | 0.6966 | 0.2436 | 0.4124 | 0.5543 |
| fa | Logistic Regression (character) | 15 | 0.5137 | 0.9412 | 0.6000 | 0.0000 | 0.7333 |
| fa | Linear SVM (character) | 15 | 0.4444 | 0.6667 | 0.6667 | 0.0000 | 0.5333 |
| fa | Linear SVM (word) | 15 | 0.4444 | 0.6667 | 0.6667 | 0.0000 | 0.5333 |
| fa | Logistic Regression (word) | 15 | 0.4381 | 0.7143 | 0.6000 | 0.0000 | 0.5333 |
| fa | Complement Naive Bayes (word) | 15 | 0.3818 | 0.5455 | 0.6000 | 0.0000 | 0.4000 |
| fa | Complement Naive Bayes (character) | 15 | 0.2741 | 0.2222 | 0.6000 | 0.0000 | 0.2667 |
| it | Linear SVM (word) | 375 | 0.5000 | 0.6925 | 0.3765 | 0.4311 | 0.5627 |
| it | Linear SVM (character) | 375 | 0.4864 | 0.6990 | 0.3429 | 0.4172 | 0.5547 |
| it | Complement Naive Bayes (word) | 375 | 0.4766 | 0.6975 | 0.3375 | 0.3949 | 0.5573 |
| it | Logistic Regression (character) | 375 | 0.4433 | 0.6944 | 0.2615 | 0.3741 | 0.5600 |
| it | Logistic Regression (word) | 375 | 0.4396 | 0.6892 | 0.2406 | 0.3889 | 0.5520 |
| it | Complement Naive Bayes (character) | 375 | 0.3644 | 0.6769 | 0.1404 | 0.2759 | 0.5333 |
| nl | Linear SVM (character) | 343 | 0.4894 | 0.7202 | 0.2344 | 0.5135 | 0.5627 |
| nl | Linear SVM (word) | 343 | 0.4657 | 0.6647 | 0.2985 | 0.4340 | 0.5219 |
| nl | Complement Naive Bayes (word) | 343 | 0.4559 | 0.6720 | 0.2435 | 0.4523 | 0.5364 |
| nl | Logistic Regression (character) | 343 | 0.4164 | 0.6649 | 0.1165 | 0.4677 | 0.5248 |
| nl | Logistic Regression (word) | 343 | 0.4132 | 0.6528 | 0.1308 | 0.4560 | 0.5160 |
| nl | Complement Naive Bayes (character) | 343 | 0.3410 | 0.6347 | 0.1250 | 0.2632 | 0.4810 |

## Held-out test metrics

| Language | Rows | Macro-F1 | Accuracy | Macro precision | Macro recall |
|---|---:|---:|---:|---:|---:|
| overall | 1147 | 0.5182 | 0.5946 | 0.5328 | 0.5150 |
| en | 423 | 0.5198 | 0.6028 | 0.5253 | 0.5195 |
| fa | 14 | 0.1667 | 0.2857 | 0.1667 | 0.1667 |
| it | 368 | 0.5098 | 0.5788 | 0.5356 | 0.5069 |
| nl | 342 | 0.5441 | 0.6140 | 0.5649 | 0.5352 |

## Held-out test per-class metrics

| Language | Class | F1 | Precision | Recall | Support |
|---|---|---:|---:|---:|---:|
| overall | NOT_HATE | 0.7239 | 0.6705 | 0.7866 | 595 |
| overall | IMPLICIT_HATE | 0.3333 | 0.4080 | 0.2817 | 252 |
| overall | EXPLICIT_HATE | 0.4974 | 0.5200 | 0.4767 | 300 |
| en | NOT_HATE | 0.7484 | 0.7080 | 0.7937 | 223 |
| en | IMPLICIT_HATE | 0.2892 | 0.3333 | 0.2553 | 94 |
| en | EXPLICIT_HATE | 0.5217 | 0.5347 | 0.5094 | 106 |
| fa | NOT_HATE | 0.5000 | 0.5000 | 0.5000 | 8 |
| fa | IMPLICIT_HATE | 0.0000 | 0.0000 | 0.0000 | 4 |
| fa | EXPLICIT_HATE | 0.0000 | 0.0000 | 0.0000 | 2 |
| it | NOT_HATE | 0.6957 | 0.6234 | 0.7869 | 183 |
| it | IMPLICIT_HATE | 0.3309 | 0.4423 | 0.2644 | 87 |
| it | EXPLICIT_HATE | 0.5027 | 0.5412 | 0.4694 | 98 |
| nl | NOT_HATE | 0.7333 | 0.6842 | 0.7901 | 181 |
| nl | IMPLICIT_HATE | 0.4211 | 0.5106 | 0.3582 | 67 |
| nl | EXPLICIT_HATE | 0.4778 | 0.5000 | 0.4574 | 94 |

## Held-out test confusion matrices

Rows are true labels and columns are predicted labels, ordered NOT_HATE, IMPLICIT_HATE, EXPLICIT_HATE.

| Language | True class | Pred NOT_HATE | Pred IMPLICIT_HATE | Pred EXPLICIT_HATE |
|---|---|---:|---:|---:|
| overall | NOT_HATE | 468 | 63 | 64 |
| overall | IMPLICIT_HATE | 113 | 71 | 68 |
| overall | EXPLICIT_HATE | 117 | 40 | 143 |
| en | NOT_HATE | 177 | 31 | 15 |
| en | IMPLICIT_HATE | 38 | 24 | 32 |
| en | EXPLICIT_HATE | 35 | 17 | 54 |
| fa | NOT_HATE | 4 | 2 | 2 |
| fa | IMPLICIT_HATE | 3 | 0 | 1 |
| fa | EXPLICIT_HATE | 1 | 1 | 0 |
| it | NOT_HATE | 144 | 20 | 19 |
| it | IMPLICIT_HATE | 44 | 23 | 20 |
| it | EXPLICIT_HATE | 43 | 9 | 46 |
| nl | NOT_HATE | 143 | 10 | 28 |
| nl | IMPLICIT_HATE | 28 | 24 | 15 |
| nl | EXPLICIT_HATE | 38 | 13 | 43 |

## Interpretation and limitations

The overall test set contains 1147 comments.
The Farsi test subset has only 14 comments (8 NOT_HATE, 4 IMPLICIT_HATE, 2 EXPLICIT_HATE); its score is highly uncertain and is not reliable standalone evidence of Farsi performance.

These results describe this dataset partition and do not establish generalization to other datasets or sarcasm detection as a capability. Sarcasm, irony, emoji, informal spelling, abbreviations, and implicit hate speech remain appropriate targets for qualitative error review.
