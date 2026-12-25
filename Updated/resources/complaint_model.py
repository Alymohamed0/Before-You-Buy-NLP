
"""Reproduce the product-disjoint complaint classification audit."""
import json
import re

from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import FunctionTransformer

from resources.engine import (
    DATA_DIR, ISSUES, TOPIC_RE, complaint_labels, load_tables, rule_labels, sentences,
)

VALIDATION = DATA_DIR / "validation"
NEGATIVE = re.compile(
    r"\b(?:problem\w*|issue\w*|return\w*|no longer|not (?:enough|good|very|work\w*|as)|"
    r"too (?:short|low|tight|loose|quiet|loud)|can.t|couldn.t|wouldn.t|won.t|uncomfortable|"
    r"broken|broke|poor|bad|awful|terrible|disappoint\w*|weak|fail\w*|doesn.t|don.t|didn.t)\b", re.I,
)
REASSURANCE = re.compile(
    r"\b(?:no (?:issues?|problems?)|never (?:had|have)|works? (?:well|perfectly|great)|"
    r"love|excellent|amazing|fantastic|perfect|great|impressed)\b", re.I,
)
CUTOFFS = (.30, .40, .50, .60, .70)


def text_feature(rows):
    return [text for text, *_ in rows]


def cue_features(rows):
    return [
        {"topic": key, "detector_agrees": rule, "negative_wording": negative,
         "reassuring_wording": reassuring, "explicit_topic": explicit}
        for _, key, rule, negative, reassuring, explicit in rows
    ]


def feature_rows(text):
    rules = complaint_labels(text)
    negative = bool(NEGATIVE.search(text))
    reassuring = bool(REASSURANCE.search(text))
    for key, pattern in TOPIC_RE.items():
        explicit = bool(pattern.search(text))
        if explicit or key in rules:
            yield text, key, key in rules, negative, reassuring, explicit


def train_model(weak, labeled):
    combined = [*weak, *labeled]
    model = make_pipeline(
        FeatureUnion([
            ("text", make_pipeline(FunctionTransformer(text_feature),
                                   TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True))),
            ("cues", make_pipeline(FunctionTransformer(cue_features), DictVectorizer())),
        ]),
        LogisticRegression(C=1, max_iter=500),
    )
    return model.fit(
        [features for _, features, _ in combined],
        [target for _, _, target in combined],
        logisticregression__sample_weight=[.12] * len(weak) + [4] * len(labeled),
    )


def scores(expected, predicted):
    tp = len(expected & predicted)
    fp = len(predicted - expected)
    fn = len(expected - predicted)
    return {
        "Precision": tp / (tp + fp) if tp + fp else 0,
        "Recall": tp / (tp + fn) if tp + fn else 0,
        "F1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
        "True positives": tp, "False positives": fp, "Missed labels": fn,
    }


def run_complaint_audit():
    split = set(json.loads((VALIDATION / "complaint_product_split.json").read_text(encoding="utf-8")))
    test = json.loads((VALIDATION / "independent_complaints.json").read_text(encoding="utf-8"))
    past = [row for file in ("audit.json", "complaint_audit.json")
            for row in json.loads((VALIDATION / file).read_text(encoding="utf-8"))]
    assert {row["product"] for row in test} <= split
    assert not {row["review_id"] for row in test}.intersection(row["review_id"] for row in past)
    test_texts = {row["text"].casefold() for row in test}
    manual = [row for row in past if row["product"] not in split and row["text"].casefold() not in test_texts]
    prior_texts = {row["text"].casefold() for row in past}
    _, reviews, _ = load_tables()
    weak = {}
    for row in reviews:
        if row["product"] in split:
            continue
        review_sentences = list(sentences(row["text"]))
        for text in review_sentences:
            if text.casefold() in prior_texts or text.casefold() in test_texts:
                continue
            features = list(feature_rows(text))
            for item in features:
                _, key, rule, negative, reassuring, _ = item
                if rule or (negative and not reassuring and row["rating"] <= 2 and len(features) == 1
                            and len(review_sentences) <= 2):
                    target = 1
                elif not negative and reassuring and row["rating"] >= 4:
                    target = 0
                else:
                    continue
                weak.setdefault((text.casefold(), key), (row["product"], item, target))
    weak = list(weak.values())
    labeled = [(row["product"], features, int(features[1] in row["labels"]))
               for row in manual for features in feature_rows(row["text"])]
    development_predictions = []
    expected_dev = {(i, topic) for i, row in enumerate(manual) for topic in row["labels"]}
    groups = [row["product"] for row in manual]
    for development, validation in GroupKFold(n_splits=4).split(manual, groups=groups):
        blocked = {groups[i] for i in validation}
        train = train_model([case for case in weak if case[0] not in blocked],
                            [case for case in labeled if case[0] not in blocked])
        rows = [(i, features) for i in validation for features in feature_rows(manual[i]["text"])]
        probabilities = train.predict_proba([features for _, features in rows])[:, 1]
        development_predictions.extend((i, features[1], float(score))
                                       for (i, features), score in zip(rows, probabilities))
    cutoff = max(CUTOFFS, key=lambda value: scores(
        expected_dev, {(i, key) for i, key, score in development_predictions if score >= value},
    )["F1"])

    model = train_model(weak, labeled)
    rows = [(i, features) for i, row in enumerate(test) for features in feature_rows(row["text"])]
    probabilities = model.predict_proba([features for _, features in rows])[:, 1]
    expected = {(i, key) for i, row in enumerate(test) for key in row["labels"]}
    methods = [
        ("Previous rules", {(i, key) for i, row in enumerate(test) for key in rule_labels(row["text"])}),
        ("Expanded rules", {(i, key) for i, row in enumerate(test) for key in complaint_labels(row["text"])}),
        ("TF-IDF logistic regression",
         {(i, features[1]) for (i, features), score in zip(rows, probabilities) if score >= cutoff}),
    ]
    return {
        "excerpts": len(test), "products": len({row["product"] for row in test}),
        "positive_labels": len(expected), "heldout_families": len(split),
        "development_excerpts": len(manual), "weak_training_pairs": len(weak), "threshold": cutoff,
        "methods": [{"Method": name, **scores(expected, guesses)} for name, guesses in methods],
    }


if __name__ == "__main__":
    print(json.dumps(run_complaint_audit(), indent=2))

