# Before You Buy · Bonus Upgrade

This copy contains the comparison, review search, recommendations, Arabic translation, Audio Scout, and a new **Review sentiment** screen. On Windows with 64-bit Python 3.13 or 3.14, open PowerShell in this folder and run **.\run.cmd setup** once, then open **run.cmd** to launch the upgrade on port 8504. Open **Before_You_Buy_Upgrade.ipynb**, section 9, for the experiment and the full results.

## 2026 reference and change

[Eman Daraghmi and Noora Zyadeh, *Sentiment Classification of Amazon Product Reviews Based on Machine and Deep Learning Techniques: A Comparative Study*, published 7 March 2026](https://doi.org/10.3390/fi18030138).

The paper's Appendix A uses word TF-IDF and logistic regression as the global baseline. The local adaptation compares that setup with an explicit class-weighted control. The upgraded representation adds character n-grams and sentence-level polarity and contrast features. It uses the same logistic-regression classifier with class weighting. Review ratings supply training labels, and review text supplies the model inputs. The implementation masks explicit star references and removes exact duplicates.

Feature selection used four brand-grouped development folds across 7,591 reviews. The final test used 2,031 reviews from 13 products across seven held-out brands. Both baselines and the upgrade use the same [fixed brand partitions](data/validation/upgrade_sentiment_split.json). The saved partitions keep training and test membership consistent across scikit-learn versions.

| Model | Macro-F1 | Accuracy |
| --- | ---: | ---: |
| Paper-style baseline | 57.04% | 82.03% |
| Class-weighted, word TF-IDF | 63.17% | 79.71% |
| Upgrade | **63.91%** | 80.90% |

Macro-F1 rises by **6.86 percentage points** against the unweighted baseline, with a paired brand-bootstrap 95% interval of **+2.38 to +12.34 points**. Accuracy falls by **1.13 points** in that comparison. Against class weighting alone, the gain is **0.74 points**, with an interval of **−1.49 to +4.86 points**. Negative recall rises from **58.56% to 76.20%** and neutral recall from **8.67% to 30.10%** against the unweighted baseline. Neutral remains the weakest class.

Results measure agreement with star-derived sentiment on the headphone dataset. They do not measure complaint detection or the paper's datasets. Reproduce them with **python -m resources.sentiment** in the project environment, or enable **REBUILD_BONUS** in section 9. The machine-readable results are in [upgrade_sentiment.json](data/validation/upgrade_sentiment.json). The bundled VADER lexicon is distributed with [its MIT license](resources/VADER_LICENSE.txt).


Compare two wireless headphone models using sampled Amazon buyer reviews. Pick an issue, read the original review excerpts, search by phrase or question, and compare related models. The application can translate a selected excerpt into Arabic using its local model.

- **[Open the app](http://127.0.0.1:8504)** or double-click [run.cmd](run.cmd).
- **[Project report](Before_You_Buy_Report.pdf)** is the presentation handoff. The app itself contains the comparison, search, and assistant screens.
- **[Before_You_Buy_Upgrade.ipynb](Before_You_Buy_Upgrade.ipynb)** contains the course methods, reproducible checks, and the eight-member division.
- **[Data](data)** includes 78 models, 9,626 written reviews, and 1,339 ratings from buyers who rated more than one included model family. The original Parquet shards are available from the [pinned source snapshot](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/tree/758b2e8f09ca2239eeac8fb9cd9ea83d19785f7a).

The ZIP includes the data and photos. Setup installs Python packages and downloads the 478 MB offline Arabic translation model. On a PC with the packages already installed, run `.\run.cmd model` to restore the checkpoint by itself. Python setup and model download require internet access.

## Optional Gemini translation and review summaries

The share ZIP uses the local assistant and translation by default. Each user can enable live Gemini features with their own key.

For an intentional per-launch override in PowerShell:

```powershell
$env:BUY_GEMINI_API_KEY = Read-Host 'Gemini API key' -MaskInput
.\run.cmd
```

Translation sends the selected public excerpt when you click **Translate to Arabic**. When Gemini is configured, the assistant sends your current question and the selected public excerpts or catalog details. It keeps earlier messages on this computer. It can also summarize the listings for named or selected models. It displays a Gemini summary with numbered sources when available.

The assistant sends the selected model names in picker order, their listing evidence, and up to four recent turns to Gemini for contextual answers. Questions such as “tell me about the models I sent” use the current selection. When Gemini is unavailable, listing highlights remain available locally.

The assistant follows **Section 7**. It uses a dialogue frame to track models, topics and the current task, including review retrieval, listing details and alternatives. Regex and a domain vocabulary extract the slots, and TF-IDF with cosine similarity retrieves the reviews. With a valid API key, Gemini summarizes the evidence. If the request fails or the key is absent, the assistant ranks the local reviews against your actual question. The local [Helsinki Marian checkpoint](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-ar) translates the complete excerpt into Modern Standard Arabic, with headphone terminology disambiguated before translation.

## Reading the results

The point-by-point comparison shows review counts and percentages for all six topics. Use the rating filter to update both models and Show flagged complaints to view the detector results. The comparison also shows up to two original excerpts per model for the selected topic. Filter by the star rating buyers gave the full review. The app uses topic matching and TF-IDF similarity to find the excerpts. Complaint cues can help order the results. Review excerpts reflect individual experiences, and the ratings shown alongside them apply to the full review.

The report covers topic relevance, a product-disjoint complaint detector audit, recommendations and translation. The [validation data](data/validation) includes the labeled audit excerpts and machine-readable figures. The review corpus is a historical sample of [Amazon Reviews ’23 Electronics](https://amazon-reviews-2023.github.io/#grouped-by-category), built from the [pinned Parquet snapshot](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/tree/758b2e8f09ca2239eeac8fb9cd9ea83d19785f7a). Comparison uses exact-variant reviews. Recommendations use product descriptions and shared buyer ratings at the model-family level.


Reproduce the complaint classification audit with `python -m resources.complaint_model` in the project environment.

## Verify the release

From the project folder, use the same environment as the app and run `python -m resources.verify_release`. With the setup environment, run `.\.venv\Scripts\python.exe -m resources.verify_release` in PowerShell. The check exercises comparison source matching, rating filters, photos, search, assistant state, local translation and invalid input.

Run `python -m resources.verify_assistant` to check selected-model context, follow-ups, changed selections and the local fallback without an API call.

## Notebook study guide

The version notebook contains the model code and interface definitions in eight named sections. Run cells in order from this folder. Section 2 contains classification and the executable bonus sentiment training and evaluation. The Streamlit interface runs separately with run.cmd.
