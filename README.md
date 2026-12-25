# Before You Buy

**An NLP-powered headphone review and comparison app** built with Python and Streamlit.

Explore buyer feedback, compare headphone models side by side, search reviews, discover alternatives and ask Audio Scout for help. The updated version adds a research-based sentiment classification experiment.

## Project structure

```text
Before-You-Buy-NLP/
├── Original/       # Course project, app, notebook and data
├── Updated/        # Bonus upgrade, app, notebook and evaluation
└── README.md       # Project overview
```

Each version contains its own `app.py`, notebook, requirements, datasets, resources and reports.

## Features

- **Compare** — compare two models by battery, calls, Bluetooth, comfort, audio and durability, with links to buyer evidence.
- **Search reviews** — search natural-language questions or use Boolean queries with product and topic filters.
- **Recommendations** — explore similar models using descriptions and shared buyer ratings.
- **Audio Scout** — ask questions about headphones and follow up on selected models. Gemini can provide conversational answers and Arabic translation when configured.
- **Arabic translation** — translate review excerpts using the local Marian model or Gemini.
- **Review sentiment** — available in Updated, with positive, neutral and negative predictions from review text.

## Quick start on Windows

Install 64-bit Python 3.13 or 3.14 and open PowerShell inside the version you want to run.

```powershell
cd Updated
.\run.cmd setup
.\run.cmd
```

Setup installs dependencies into a local virtual environment and downloads the approximately 478 MB Arabic translation checkpoint. Internet access is needed for setup. The updated app opens at http://127.0.0.1:8504.

For the original version, run the same commands inside `Original`. Its default port is 8501.

To select a different port, run `.\run.cmd 8505` from the version folder. To restore the translation model, run `.\run.cmd model` from the version folder.

## Gemini

Live Gemini features use your own API key. In PowerShell, from the chosen version folder, run

```powershell
$env:BUY_GEMINI_API_KEY = Read-Host 'Gemini API key' -MaskInput
.\run.cmd
```

The app can use local review retrieval and translation when Gemini is unavailable. Gemini requests send the question and selected product information or public review excerpts to the service.

## Notebook study guide

Each version has one notebook containing its model implementations, evaluation functions and Streamlit interface definitions. The notebook does not import the project's Python modules. Run it from its version folder to load the bundled data and resources. The app remains available through app.py and run.cmd.

| Section | Member | Responsibility |
| --- | --- | --- |
| 1 | Abdo | Data preparation |
| 2 | Osama | Classification and evaluation, plus the sentiment bonus in Updated |
| 3 | Ahmed | Boolean and ranked retrieval |
| 4 | Nour | Recommendations |
| 5 | Abdullah | Translation |
| 6 | Mahmoud Allam | Dialogue state and follow-ups |
| 7 | Ali | AI answers and integrated comparison |
| 8 | Mahmoud Yousry | Streamlit interface |

The Updated notebook trains and evaluates the selected bonus pipeline inside Section 2. The optional full search repeats all development folds. The Original notebook has no sentiment bonus.

## Before and after the bonus

| Area | Original | Updated |
| --- | --- | --- |
| Application | Headphone comparison, review search, recommendations and assistant | Keeps these features and adds a **Review sentiment** screen |
| Classification | Topic and complaint analysis for review evidence | Adds three-class whole-review sentiment: positive, neutral and negative |
| Text features | Course methods include word TF-IDF for classification and retrieval | Bonus experiment combines word and character TF-IDF with sentence polarity and contrast cues |
| Training | Original course models | Bonus experiment uses class-weighted logistic regression and compares it with unweighted and weighted word-only baselines |
| Evaluation | Course checks and existing review audits | Section 2 adds fixed brand-held-out testing, grouped development folds, per-class metrics and confusion matrices |

The bonus experiment uses star ratings as proxy sentiment labels. On 2,031 held-out reviews, macro-F1 rises from 57.04% for the paper-style baseline to 63.91% for the selected pipeline. Accuracy moves from 82.03% to 80.90%. Class weighting alone reaches 63.17% macro-F1, so the incremental gain from the additional features remains uncertain.

The paper-style baseline is reproduced within the bonus experiment on the same split as the upgrade. The original app's complaint detector is a separate task, and its scores are not directly comparable to these sentiment scores.

## Bonus upgrade

The Updated pipeline adapts the word TF-IDF and logistic regression baseline from a **2026** Amazon review sentiment study. The experiment adds character n-grams, sentence polarity and contrast cues, and class weighting. The notebook compares the baseline, a class-weighted control and the selected configuration.

| Model | Macro-F1 | Accuracy |
| --- | ---: | ---: |
| Paper-style baseline | 57.04% | 82.03% |
| Class-weighted word TF-IDF | 63.17% | 79.71% |
| Updated pipeline | **63.91%** | 80.90% |

The test set contains 2,031 reviews from seven brands held out of training. Macro-F1 improves by 6.86 percentage points over the unweighted baseline. Accuracy decreases by 1.13 points. The additional 0.74-point gain over class weighting alone has a paired 95% interval of −1.49 to +4.86 points. Neutral sentiment remains the hardest class.

Read [the bonus pipeline in Section 2 of the upgraded notebook](Updated/Before_You_Buy_Upgrade.ipynb), [the measured results](Updated/data/validation/upgrade_sentiment.json) and [the fixed brand splits](Updated/data/validation/upgrade_sentiment_split.json).

Research reference — Eman Daraghmi and Noora Zyadeh, *Sentiment Classification of Amazon Product Reviews Based on Machine and Deep Learning Techniques: A Comparative Study*, Future Internet, 7 March 2026. [Published paper](https://doi.org/10.3390/fi18030138).

## Data and course materials

The included catalog contains 78 headphone models and 9,626 sampled written reviews. The data comes from the [Amazon Reviews 2023 Electronics snapshot](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/tree/758b2e8f09ca2239eeac8fb9cd9ea83d19785f7a). Star ratings provide proxy sentiment labels for the bonus experiment.

- [Original notebook](Original/Before_You_Buy.ipynb)
- [Updated notebook](Updated/Before_You_Buy_Upgrade.ipynb)
- [Project report](Updated/Before_You_Buy_Report.pdf)
- [Team report](Updated/Before_You_Buy_Team_Report.pdf)
- [Original setup and details](Original/README.md)
- [Updated setup and details](Updated/README.md)

## Reproduce and verify

From `Updated`, with its environment activated or using its Python executable

```powershell
.\.venv\Scripts\python.exe -m resources.sentiment
.\.venv\Scripts\python.exe -m resources.verify_release
```

The first command repeats the grouped sentiment experiment and writes the results to `data/validation/upgrade_sentiment.json`. The second exercises the app, review evidence, translation and sentiment form. The notebook also contains the saved experiment outputs.

