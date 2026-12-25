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

## Original and Updated

Original contains the course comparison, search, recommendations, translation and assistant. Updated adds the three-class sentiment pipeline and its Streamlit screen. Section 2 of the Updated notebook trains and evaluates the bonus against the baseline on held-out brands. The selected configuration comes from development folds.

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
