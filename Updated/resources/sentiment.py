"""Text-only review sentiment and grouped evaluation for the 2026 bonus."""
from functools import lru_cache
from html import unescape
import json
from pathlib import Path
import re
import unicodedata

from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.stem.snowball import EnglishStemmer
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from resources.engine import DATA_DIR, load_tables

LABELS = ("Negative", "Neutral", "Positive")
RESULTS = DATA_DIR / "validation" / "upgrade_sentiment.json"
SPLIT = DATA_DIR / "validation" / "upgrade_sentiment_split.json"
SEED = 2026
BASELINE = "Paper-style baseline"
BALANCED = "Balanced baseline"
SENTIMENT_WORDS = {"not", "no", "never", "cannot", "neither", "without", "but", "however", "although", "yet"}
STOP_WORDS = ENGLISH_STOP_WORDS - SENTIMENT_WORDS
STEMMER = EnglishStemmer()
RATING_CUE = (
    r"\b(?:[0-5](?:\.\d+)?|zero|one|two|three|four|five)\s*[-– ]?\s*stars?\b"
    r"|\b[0-5](?:\.\d+)?\s*(?:/|(?:out\s+)?of)\s*(?:5|five)(?!\d)\b"
)
CONTRAST = re.compile(r"\b(?:but|however|although|though|yet|except|otherwise|on the other hand)\b", re.I)
WORD_OR_BOUNDARY = re.compile(r"[a-z]+|[.!?,;:]", re.I)
MODELS = {
    BASELINE: ("baseline", None),
    BALANCED: ("baseline", "balanced"),
    "Word and character TF-IDF": ("characters", None),
    "TF-IDF and sentiment cues": ("cues", None),
    "TF-IDF and sentiment cues, balanced": ("cues", "balanced"),
    "All features": ("all", None),
    "All features, balanced": ("all", "balanced"),
}
BRAND_OVERRIDES = {
    "B07TBRYDBV": "bluedio",
    "B07B9R67WR": "soundcore",
    "B0C1ZHJRGB": "unbranded",
    "B07VD3M6M3": "unbranded",
    "B07GWWQK76": "unbranded",
    "B07S9W5F2L": "beartwo",
    "B01LMNY70M": "sportop",
}


@lru_cache(maxsize=20000)
def clean_text(text):
    text = unicodedata.normalize("NFKC", unescape(text)).replace("’", "'")
    text = re.sub(r"<[^>]+>|https?://\S+", " ", text, flags=re.I)
    text = re.sub(RATING_CUE, " ", text, flags=re.I)
    text = re.sub(r"\bcan't\b", "cannot", text, flags=re.I)
    text = re.sub(r"\bwon't\b", "will not", text, flags=re.I)
    return re.sub(r"n['’]t\b", " not", text, flags=re.I).strip()


@lru_cache(maxsize=32000)
def stem(word):
    return STEMMER.stem(word)


@lru_cache(maxsize=20000)
def paper_tokens(text):
    """Approximate the paper's word and negation preprocessing without external corpora."""
    tokens = []
    negate = False
    for word in WORD_OR_BOUNDARY.findall(clean_text(text).lower()):
        if not word.isalpha() or word in {"but", "however", "although", "yet"}:
            negate = False
        if word.isalpha() and (negate or word not in STOP_WORDS):
            tokens.append(stem(word) + ("_NEG" if negate else ""))
        if word in {"not", "no", "never", "cannot", "neither", "without"}:
            negate = True
    return tuple(tokens)


@lru_cache(maxsize=1)
def analyzer():
    lexicon = Path(__file__).with_name("vader_lexicon.txt").as_posix()
    return SentimentIntensityAnalyzer(f"file:{lexicon}")


@lru_cache(maxsize=20000)
def document_cues(text):
    cleaned = clean_text(text)
    score = analyzer().polarity_scores(cleaned)
    clauses = [part.strip() for part in re.split(r"[.!?;]+|\b(?:but|however|although|though|yet|except)\b",
                                                  cleaned, flags=re.I) if part.strip()]
    clause_scores = [analyzer().polarity_scores(part)["compound"] for part in clauses] or [0.0]
    maximum, minimum = max(clause_scores), min(clause_scores)
    return (
        score["pos"], score["neg"], score["neu"], score["compound"],
        maximum, minimum, np.mean(clause_scores), clause_scores[-1],
        min(maximum, -minimum), np.mean(np.array(clause_scores) > 0.05),
        np.mean(np.array(clause_scores) < -0.05), bool(CONTRAST.search(cleaned)),
        np.log1p(len(cleaned.split())),
    )


def sentiment_cues(texts):
    return np.array([document_cues(str(text)) for text in texts])


def make_pipeline(name):
    kind, weight = MODELS[name]
    word = TfidfVectorizer(tokenizer=paper_tokens, token_pattern=None, lowercase=False,
                           ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=40000)
    features = [("word", word)]
    if kind in {"characters", "all"}:
        characters = TfidfVectorizer(analyzer="char_wb", preprocessor=clean_text, ngram_range=(3, 5),
                                    min_df=3, sublinear_tf=True, max_features=42000)
        features.append(("character", characters))
    if kind in {"cues", "all"}:
        cues = Pipeline([("scores", FunctionTransformer(sentiment_cues)), ("scale", StandardScaler())])
        features.append(("sentiment", cues))
    union = FeatureUnion(features, transformer_weights={"sentiment": 0.30} if kind in {"cues", "all"} else None)
    return Pipeline([
        ("features", union),
        ("classifier", LogisticRegression(C=2.0, class_weight=weight, max_iter=400, random_state=SEED)),
    ])


def dataset(directory=DATA_DIR):
    products, reviews, _ = load_tables(directory)
    brands = {}
    for product in products:
        title = product["title"].lower()
        first = re.match(r"[\w-]+", title).group()
        brand = "soundcore" if "soundcore" in title or first == "anker" else first
        brands[product["id"]] = BRAND_OVERRIDES.get(product["id"], brand)
    seen = set()
    rows = []
    for review in sorted(reviews, key=lambda item: item["id"]):
        cleaned = clean_text(review["text"])
        key = " ".join(re.findall(r"[a-z0-9]+", cleaned.lower()))
        if len(key.split()) < 3 or key in seen:
            continue
        seen.add(key)
        rating = review["rating"]
        label = 0 if rating < 3 else 1 if rating == 3 else 2
        rows.append((review["id"], review["text"], label, brands[review["product"]], review["product"]))
    return tuple(np.array(column) for column in zip(*rows))


def load_split(brands):
    """Reuse the original evaluation partitions across scikit-learn versions."""
    manifest = json.loads(SPLIT.read_text(encoding="utf-8"))
    groups = [set(fold) for fold in [manifest["test_brands"], *manifest["development_folds"]]]
    if set.union(*groups) != set(brands) or sum(map(len, groups)) != len(set(brands)):
        raise ValueError("The sentiment data brands do not match the fixed evaluation split.")
    held_out = np.isin(brands, manifest["test_brands"])
    development = np.flatnonzero(~held_out)
    folds = []
    for validation_brands in manifest["development_folds"]:
        in_fold = np.isin(brands[development], validation_brands)
        folds.append((np.flatnonzero(~in_fold), np.flatnonzero(in_fold)))
    return development, np.flatnonzero(held_out), folds


def scores_from(matrix):
    diagonal = matrix.diagonal()
    precision = diagonal / np.maximum(matrix.sum(axis=0), 1)
    recall = diagonal / np.maximum(matrix.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return {
        "accuracy": float(diagonal.sum() / matrix.sum()), "macro_f1": float(f1.mean()),
        "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
        "per_class": {
            name: dict(precision=float(precision[i]), recall=float(recall[i]), f1=float(f1[i]),
                       support=int(matrix[i].sum())) for i, name in enumerate(LABELS)
        },
        "confusion_matrix": matrix.tolist(),
    }


def evaluate():
    ids, texts, labels, brands, products = dataset()
    dev, test, folds = load_split(brands)
    validation = {}
    for name in MODELS:
        oof = np.empty(len(dev), dtype=int)
        for build, check in folds:
            model = make_pipeline(name).fit(texts[dev][build], labels[dev][build])
            oof[check] = model.predict(texts[dev][check])
        validation[name] = scores_from(confusion_matrix(labels[dev], oof, labels=range(3)))["macro_f1"]
        print(f"{name}: development macro-F1 {validation[name]:.4f}", flush=True)
    winner = max(MODELS, key=validation.get)
    result = finish_evaluation(ids, texts, labels, brands, products, dev, test, validation, winner)
    print(json.dumps(result, indent=2), flush=True)
    return result


def finish_evaluation(ids, texts, labels, brands, products, dev, test, validation, winner):
    predictions = {}
    for name in dict.fromkeys((BASELINE, BALANCED, winner)):
        model = make_pipeline(name).fit(texts[dev], labels[dev])
        predictions[name] = model.predict(texts[test])
    actual = labels[test]
    tested = {name: scores_from(confusion_matrix(actual, prediction, labels=range(3)))
              for name, prediction in predictions.items()}
    intervals = {
        name: paired_interval(actual, predictions[name], predictions[winner], brands[test])
        for name in (BASELINE, BALANCED)
    }
    result = {
        "seed": SEED,
        "source_reviews": len(load_tables()[1]), "usable_reviews": len(ids),
        "development": {"reviews": len(dev), "brands": sorted(set(brands[dev])), "products": len(set(products[dev]))},
        "test": {"reviews": len(test), "brands": sorted(set(brands[test])), "products": len(set(products[test]))},
        "validation_macro_f1": validation, "winner": winner, "test_metrics": tested,
        "macro_f1_delta_95_ci": intervals[BASELINE],
        "balanced_baseline_delta_95_ci": intervals[BALANCED],
    }
    RESULTS.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def paired_interval(actual, baseline, upgraded, brands):
    groups = [brands == group for group in sorted(set(brands))]
    paired = np.array([
        [confusion_matrix(actual[group], prediction[group], labels=range(3))
         for prediction in (baseline, upgraded)]
        for group in groups
    ])
    rng = np.random.default_rng(SEED)
    deltas = []
    for bootstrapped in rng.integers(len(groups), size=(2000, len(groups))):
        base, upgrade = paired[bootstrapped].sum(axis=0)
        deltas.append(scores_from(upgrade)["macro_f1"] - scores_from(base)["macro_f1"])
    return np.quantile(deltas, [0.025, 0.975]).tolist()


def fit_deployed():
    _, texts, labels, brands, _ = dataset()
    dev, _, _ = load_split(brands)
    selected = json.loads(RESULTS.read_text(encoding="utf-8"))["winner"]
    return make_pipeline(selected).fit(texts[dev], labels[dev])


if __name__ == "__main__":
    evaluate()


