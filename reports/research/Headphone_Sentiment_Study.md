# Brand-Held-Out Evaluation of Sentiment Features for Headphone Reviews

**Before You Buy | Project research manuscript | 2026**

Ali, Osama, Ahmed, Abdo, Nour, Abdullah, Mahmoud Allam, Mahmoud Yousry

## Abstract

Headphone reviews often combine praise and criticism, while positive ratings dominate the available data. This study evaluates whether character n-grams, lexicon-based sentiment cues and class weighting improve a word TF-IDF logistic regression baseline. We use 9,622 cleaned reviews and reserve entire brands for testing. The selected pipeline achieves 63.91% macro-F1 on 2,031 held-out reviews, compared with 57.04% for the unweighted word baseline and 63.17% for a balanced word baseline. Accuracy falls from 82.03% to 80.90% relative to the unweighted baseline. The gain over the balanced baseline is small and uncertain. The resulting classifier is integrated into the Updated application as an English review-sentiment screen.

## 1. Introduction

Before You Buy helps users compare headphones through review search, topic evidence and product recommendations. A review can praise sound while criticizing calls or battery life. An overall sentiment label is useful as a compact summary, but it cannot replace topic-specific evidence.

Our research question is whether lightweight text features and balanced training improve three-class sentiment on brands unseen during training. We compare a word-only baseline, a balanced word baseline and a richer pipeline under the same fixed split. The contribution is an application-specific experiment and implementation with transparent limitations. Appendices A and B assign the presentation sections to the eight team members.

## 2. Study scope

The Original application provides comparison, search, recommendations, translation and a conversational assistant. Updated retains these functions and adds review sentiment. The word-only baseline in this study is a comparison model trained within the bonus experiment. It is distinct from the Original application's complaint and topic retrieval components.

<!-- pagebreak -->

## 3. Data and preprocessing

The project catalog contains 78 headphone and earbud products and 9,626 source reviews. After cleaning and removing duplicate or very short normalized texts, 9,622 reviews remain. Labels are derived from ratings: below 3 is Negative, 3 is Neutral, and above 3 is Positive. These labels are proxies for sentiment. The rating is not an input feature.

Text normalization handles Unicode, HTML, URLs and contracted negation. Explicit star-rating phrases are removed. The word tokenizer stems words, retains important negation and contrast terms, and marks words under negation until a boundary. Duplicate detection uses normalized alphanumeric text.

## 4. Methods

The paper-style baseline uses word unigram and bigram TF-IDF with logistic regression. Word features use minimum document frequency 2, sublinear term frequency and a maximum of 40,000 features. A second baseline uses the same features with balanced class weights.

The updated feature union adds character-within-word 3- to 5-grams with minimum document frequency 3 and up to 42,000 features. VADER supplies whole-review and clause-level scores, including polarity, contrast and length cues. These numeric features are standardized and multiplied by 0.30 before concatenation. The final logistic regression uses C = 2.0 and balanced class weights.

**Pipeline**

Review text -> cleaning -> word TF-IDF + character TF-IDF + scaled sentiment cues -> balanced logistic regression -> Negative / Neutral / Positive

## 5. Evaluation protocol

The fixed split assigns 7,591 reviews from development brands and 2,031 reviews from seven held-out brands. Four development folds group reviews by brand. Each candidate is trained on the training portion of each fold, with preprocessing fitted within that training portion. Out-of-fold macro-F1 selects the configuration. Final models train on development data and are evaluated on the same held-out brands. The fixed split and seed 2026 are recorded in the repository.

<!-- pagebreak -->

## 6. Results

All values below are percentages on the same held-out test set. Macro metrics average the three class scores equally.

| Model | Accuracy | Macro-F1 | Macro precision | Macro recall |
| --- | ---: | ---: | ---: | ---: |
| Paper-style baseline | 82.03 | 57.04 | 71.33 | 55.04 |
| Balanced word baseline | 79.71 | 63.17 | 62.29 | 64.23 |
| Updated, all features | 80.90 | 63.91 | 63.01 | 65.07 |

The selected configuration achieved 62.84% development macro-F1, compared with 54.62% for the unweighted word baseline. On the held-out brands, its macro-F1 gain was 6.86 percentage points over the unweighted baseline and 0.74 points over the balanced word baseline. Accuracy was 1.13 points lower than the unweighted baseline.

| Updated class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Negative | 66.13 | 76.20 | 70.81 | 374 |
| Neutral | 30.57 | 30.10 | 30.33 | 196 |
| Positive | 92.32 | 88.91 | 90.59 | 1,461 |

## 7. Uncertainty

A paired bootstrap resamples held-out brands 2,000 times and recomputes the macro-F1 difference. The 95% interval for the gain over the unweighted baseline is 2.38 to 12.34 points. Against the balanced word baseline it is -1.49 to 4.86 points. The latter interval includes zero, so the extra features have no clear demonstrated advantage over class weighting alone in this test.

The positive class accounts for 1,461 of 2,031 test reviews. Neutral performance is substantially lower than positive performance. The results support reporting class-level scores alongside accuracy.

<!-- pagebreak -->

## 8. Discussion and limitations

The improvement over the unweighted baseline is most useful as evidence that class imbalance matters for this task. Character features and sentiment cues add computation, and the comparison with the balanced baseline does not establish a reliable gain. The model should therefore be treated as a review aid, not as a verified measure of product quality.

Rating-derived labels can disagree with the language of a review. Neutral includes mixed or ambiguous cases. The seven held-out brands represent a limited sample, and brand assignments are derived from catalog titles with a small set of manual overrides. The experiment uses English reviews from a single product category. A larger independently annotated test set and an ablation study with more brands would help separate feature effects.

## 9. Implementation and reproduction

The implementation is in Updated/resources/sentiment.py. The dataset function constructs labels and removes duplicates. make_pipeline defines feature unions and logistic regression. load_split reads the fixed brand partitions. evaluate selects the configuration on development folds. finish_evaluation records held-out metrics and paired_interval computes the brand bootstrap. fit_deployed fits the selected configuration on development data for the app.

The Updated notebook, Before_You_Buy_Upgrade.ipynb, presents the bonus in Section 2. The Review sentiment screen in Updated/app.py accepts English text. Original/Before_You_Buy.ipynb documents the course baseline application.

From the Updated directory, run the following with the project environment. Full evaluation trains several models and may take time.

    python -m resources.sentiment

Saved evidence is in data/validation/upgrade_sentiment.json and data/validation/upgrade_sentiment_split.json. The evaluation prints fresh results without overwriting those files.

## References

[1] Hutto, C. J., and Gilbert, E. (2014). VADER: A Parsimonious Rule-Based Model for Sentiment Analysis of Social Media Text. Proceedings of ICWSM.

[2] Salton, G., and Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. Information Processing & Management, 24(5), 513-523.

[3] Amazon Reviews '23. Dataset documentation. https://amazon-reviews-2023.github.io/

**Manuscript status:** Original course-project research manuscript, prepared in 2026. It has not been submitted, peer reviewed or published. No external 2026 publication or acceptance is claimed.

<!-- pagebreak -->

## Appendix A. Presentation guide for members 1-4

These responsibilities follow the project study guide. Each member can explain the listed idea, show its code and describe one example. The sentiment experiment itself is covered in Sections 3-7.

**1. Abdo - Data preparation**

Explain where the product and review tables enter the system, how reviews stay linked to their products, and how the sentiment labels are derived from ratings. Show load_tables() in Updated/resources/engine.py and dataset() in Updated/resources/sentiment.py. Use one review to demonstrate text cleaning and its rating-derived label. Study Sections 3 and 5.

**2. Osama - Classification and the bonus pipeline**

Explain the word-only baseline, the balanced baseline and the added character and VADER features. Show make_pipeline(), document_cues(), evaluate() and paired_interval() in Updated/resources/sentiment.py. Walk through the held-out macro-F1 table and explain why the gain over the balanced baseline is uncertain. Study Sections 4-7.

**3. Ahmed - Search and retrieval**

Explain how Boolean search combines terms and how TF-IDF ranks matching review text. Show BooleanIndex, RankedIndex and Catalog.search() in Updated/resources/engine.py. Demonstrate a query such as battery AND charging, then compare it with a natural-language search. This is an application component described in Sections 1-2.

**4. Nour - Recommendations**

Explain how product descriptions support content similarity and how shared ratings contribute to collaborative similarity. Show Recommender.fit() and Recommender.suggest() in Updated/resources/engine.py. Demonstrate a suggestion for a selected headphone and explain why sparse shared ratings limit confidence. Study the application scope in Sections 1-2.

<!-- pagebreak -->

## Appendix B. Presentation guide for members 5-8

**5. Abdullah - Arabic translation**

Explain how the app translates an English review into Arabic and why negation, model names and quantities matter. Show translate() and translate_for_app() in Updated/resources/engine.py. Demonstrate a short review containing a contrast, such as praise followed by a battery complaint. The translation feature belongs to the shared application scope in Section 2.

**6. Mahmoud Allam - Dialogue state**

Explain how the assistant keeps track of selected models and topics across turns. Show Frame, advance(), contextual_opinion() and contextual_followup() in Updated/resources/engine.py. Demonstrate a question about calls followed by a short question such as "What do you think?" Study Sections 1-2.

**7. Ali - Team leader and AI integration**

Introduce the project and its main user workflow, then explain how Audio Scout receives selected models and review evidence. Show summarize_reviews(), answer_general_question() and gemini_answer() in Updated/resources/engine.py. Demonstrate a grounded answer with source numbers. Close with the headline result and its limitation from Sections 6-8. Ali coordinates the transitions between speakers.

**8. Mahmoud Yousry - Streamlit interface**

Explain how users navigate comparison, search, the assistant and the Updated sentiment screen. Show main(), show_comparison(), show_search(), show_assistant() and show_sentiment() in Updated/app.py. Demonstrate one review prediction and where the output appears. Study Section 2 and the implementation mapping in Section 9.
