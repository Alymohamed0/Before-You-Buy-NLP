# Before You Buy

Compare headphone reviews, search the catalog, find similar models and ask the assistant a follow-up.

## Run the app

Extract the entire ZIP. Open a terminal inside the extracted Before_You_Buy folder with Python 3.13 or 3.14, then run:

    python -m pip install -r requirements.txt
    python -m streamlit run app.py

Open [the app](http://127.0.0.1:8501) if it does not open automatically. Open Before_You_Buy.ipynb in VS Code with the Jupyter extension or in Jupyter using the same Python environment.

## Translation and Gemini

Comparison, review search, recommendations, and the basic assistant work from the included CSV files. Optional Gemini summaries and translation use your own Gemini key. In PowerShell, set it for this launch using a hidden prompt:

    $env:GEMINI_API_KEY = Read-Host 'Gemini API key' -MaskInput
    python -m streamlit run app.py

If Gemini is unavailable, the first local Arabic translation downloads the [Helsinki Marian model](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-ar) to Hugging Face's cache. The translation section in the notebook uses the same model. Allow about 480 MB for this one-time download. Local translation works offline once the model is cached. To fetch it before the demo, run:

    python -c "from app import translation_checkpoint; print(translation_checkpoint())"

## What's included

- app.py and Before_You_Buy.ipynb are the two code files.
- The catalog includes 78 models, 9,626 written reviews, and 1,339 shared-buyer ratings. Product photos and evaluation inputs are included.
- The evaluation and team assignments are in the two PDFs.
- The original Electronics Parquet files are available from the [pinned source snapshot](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/tree/758b2e8f09ca2239eeac8fb9cd9ea83d19785f7a).


## Notebook study guide

The version notebook contains the model code and interface definitions in eight named sections. Run cells in order from this folder. Section 2 contains classification. The sentiment bonus is available only in Updated. The Streamlit interface runs separately with run.cmd.
