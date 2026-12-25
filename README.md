# Before You Buy

An NLP application for comparing headphone reviews. The project contains two versions and one shared set of data and model resources.

## Run

From this folder on Windows:

~~~powershell
.\run.cmd setup
.\run.cmd Original
.\run.cmd Updated
~~~

Setup reuses the local runtime when available or creates one shared Python environment. It restores the Arabic translation checkpoint if needed. Original opens on port 8501 and Updated on 8504. Use `.\run.cmd Updated 8505` to choose a port. Each version also has its own run.cmd launcher.

## Files

~~~text
NLP/
  Original/              Course baseline, app.py and one notebook
  Updated/               Bonus version, app.py and one notebook
  data/                  Shared CSV tables and evaluation inputs
  assets/product_images/ Product photos
  models/translation_model_big/ Arabic tokenizer and checkpoint
  reports/              Project and team reports
  requirements.txt       Shared Python dependencies
  run.cmd                Setup and launcher
~~~

Each app.py contains the Streamlit interface. The resources folders hold the Python implementations and files the app needs. Each notebook includes model code, examples and evaluation in study order. Open it with the version folder as the working directory. Large translation weights are downloaded during setup and excluded from Git.

Project and team PDFs are in [reports](reports).

## Study guide

| Section | Member | Focus |
| --- | --- | --- |
| 1 | Abdo | Data preparation |
| 2 | Osama | Classification and the Updated bonus |
| 3 | Ahmed | Boolean and ranked retrieval |
| 4 | Nour | Recommendations |
| 5 | Abdullah | Translation |
| 6 | Mahmoud Allam | Dialogue state |
| 7 | Ali | AI answers and integration |
| 8 | Mahmoud Yousry | Streamlit interface in app.py |

## Original vs Updated

Both versions use the same headphone catalog, reviews, product photos and Arabic translation resources. Both include comparison, search, recommendations and Audio Scout. The Updated version keeps these features and adds a separate review-sentiment workflow.

| Area | Original | Updated |
| --- | --- | --- |
| Course application | Compare models and review topics, search, recommend alternatives, translate reviews and chat | Keeps the same application features |
| Sentiment screen | Not included | Review sentiment screen accepts English text and predicts Negative, Neutral or Positive |
| Bonus implementation | No three-class sentiment pipeline | Feature experiments, grouped evaluation, selected pipeline and prediction in Streamlit |
| Study notebook | [Original notebook](Original/Before_You_Buy.ipynb) | [Updated notebook](Updated/Before_You_Buy_Upgrade.ipynb), with the bonus in Section 2 |

## Bonus — improving the sentiment pipeline

The bonus is implemented in [Updated/resources/sentiment.py](Updated/resources/sentiment.py) and exposed through the **Review sentiment** screen. It predicts the overall tone of a review from its text. Ratings provide training labels only. Ratings below 3 map to Negative, 3 to Neutral, and above 3 to Positive. Explicit star-rating phrases are removed from the text features.

### What changed

1. The **paper-style baseline** uses word TF-IDF with negation handling and logistic regression. It is a local approximation of the preprocessing approach, not a reproduction of a published result.
2. The **updated pipeline** adds character n-gram TF-IDF, VADER sentiment cues for the whole review and individual clauses, and balanced class weights. Character features help with spelling variation. Clause cues help represent reviews containing both praise and criticism.
3. Candidate configurations are compared using four development folds grouped by brand. The configuration with the highest development macro-F1 is selected before evaluation on the held-out brands. The app fits the selected model on development data only.

### Held-out results

The dataset contains 9,626 source reviews. After cleaning and deduplication, 9,622 were usable. Development used 7,591 reviews. The held-out test used 2,031 reviews from 7 brands and 13 products.

| Model | Test accuracy | Test macro-F1 | Macro precision | Macro recall |
| --- | ---: | ---: | ---: | ---: |
| Paper-style baseline | 82.03% | 57.04% | 71.33% | 55.04% |
| Balanced word baseline | 79.71% | 63.17% | 62.29% | 64.23% |
| Updated, all features + class weights | 80.90% | 63.91% | 63.01% | 65.07% |

The updated model improves macro-F1 by **6.86 percentage points** over the paper-style baseline. Accuracy decreases by 1.13 points. Macro-F1 gives each class equal weight, which matters because Positive reviews are much more frequent. Neutral remains difficult, with test F1 of 30.33%.

The brand-bootstrap 95% interval for the macro-F1 gain over the paper-style baseline is approximately 2.38 to 12.34 points. Against the balanced word baseline, the gain is 0.74 points and its interval is approximately -1.49 to 4.86 points. The evidence for an advantage over that stronger baseline is therefore inconclusive.

### Reproduce and inspect

- [Saved metrics and confusion matrices](data/validation/upgrade_sentiment.json)
- [Fixed brand split and development folds](data/validation/upgrade_sentiment_split.json)
- [Updated notebook](Updated/Before_You_Buy_Upgrade.ipynb), Section 2, contains the training and evaluation steps.

From the Updated folder, run the following with the shared environment. Full evaluation trains multiple models and can take time.

~~~powershell
..\.venv\Scripts\python.exe -m resources.sentiment
~~~

The evaluation prints the results. The saved metrics and split files are the reference for the table above. The seed value 2026 controls reproducibility and does not establish a paper publication date.

## Project research manuscript

The team manuscript [Headphone Sentiment Study (PDF)](reports/research/Headphone_Sentiment_Study.pdf) explains the experiment, the baseline, the updated pipeline, held-out results and limitations. The [Word document](reports/research/Headphone_Sentiment_Study.docx) and [editable Markdown](reports/research/Headphone_Sentiment_Study.md) contain the same study. Appendices A and B assign a presentation section, code references and a demonstration to each of the eight members.

| Paper section | Implementation |
| --- | --- |
| Data and labels | dataset() in [sentiment.py](Updated/resources/sentiment.py) |
| Features and classifier | make_pipeline(), paper_tokens(), document_cues() |
| Brand split and evaluation | load_split(), evaluate(), finish_evaluation(), paired_interval() |
| Application | fit_deployed() and the Review sentiment screen in [app.py](Updated/app.py) |
| Study notebook | [Updated notebook, Section 2](Updated/Before_You_Buy_Upgrade.ipynb) |

The manuscript is an original course-project draft prepared in 2026. It has not been peer reviewed or published. If the instructor requires an independently published 2026 paper for double bonus, this draft does not establish eligibility. The results in the manuscript were checked by retraining the three reported models on the fixed split.

## Audio Scout and Gemini

Gemini is optional. Set GEMINI_API_KEY in the environment before launching to enable live answers and translation in both versions. Updated also supports the existing local Gemini configuration on this PC. In the assistant, select models and ask “How are the calls?”, then “What do you think?” The follow-up uses the same displayed excerpts and model context. Local review retrieval remains available without Gemini. Audio Scout introduces itself when the assistant opens, uses the selected models and recent conversation to interpret follow-ups, and cites review or listing sources for product claims. It can explain app features and headphone concepts. Live prices and stock are outside the catalog.

## Checks

From Updated, use the shared virtual environment if setup created it:

~~~powershell
..\.venv\Scripts\python.exe -m tests.verify_grounding
..\.venv\Scripts\python.exe -m tests.verify_assistant
..\.venv\Scripts\python.exe -m tests.verify_release
~~~

On this PC, the existing local runtime can also be used:

~~~powershell
$env:PYTHONPATH = (Resolve-Path ..\.runtime).Path
py -3.14 -m tests.verify_assistant
py -3.14 -m tests.verify_release
~~~

The release check includes local translation and requires the downloaded checkpoint. Evaluation inputs and saved results are in data/validation.
