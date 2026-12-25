"""Streamlit interface for the original course project."""
import base64
import json
import os
import re
from html import escape, unescape
from pathlib import Path

import streamlit as st

from resources.engine import (
    CSV_FILES,
    Catalog,
    DATA_DIR,
    Frame,
    ISSUES,
    ROOT,
    TranslationSetupError,
    advance,
    answer_general_question,
    summarize_reviews,
    translate_for_app,
)

# Shared interface components

MODEL_NAMES = {
    "B09KQC7Z4S": "Bose QuietComfort 35 II",
    "B08DBDSVBC": "Sony WH-1000XM4",
    "B08PFW1S1V": "Soundcore Life Q20",
    "B08VD2NX25": "Soundcore Life Q30",
    "B096WPKZNR": "Sony WF-1000XM4",
}

def model_name(product):
    if product["id"] in MODEL_NAMES:
        return MODEL_NAMES[product["id"]]
    name = re.split(r"\s+[–—|]\s+|,\s+", product["title"], maxsplit=1)[0].strip()
    return name[:76].rstrip() + "…" if len(name) > 76 else name

def model_url(product):
    return f"https://www.amazon.com/dp/{product['variant']}"

@st.cache_data(show_spinner=False)
def picture(product_id):
    path = ROOT.parent / "assets" / "product_images" / f"{product_id}.jpg"
    if path.is_file():
        return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
    return ""

def masthead():
    st.html(
        '<header class="masthead"><div class="brand"><span class="brand-icon" aria-hidden="true">'
        '✓</span><span>Before You Buy</span></div>'
        '<a class="source-link" href="https://amazon-reviews-2023.github.io/" target="_blank" '
        'rel="noopener noreferrer">Data source · Amazon Reviews ’23 ↗</a></header>'
    )

def page_intro(title, description):
    st.html(
        f'<section class="page-intro"><h1>{escape(title)}</h1>'
        f'<p>{escape(description)}</p></section>'
    )

def hero(catalog):
    hero_id = "B08DBDSVBC"
    photo = picture(hero_id) if hero_id in catalog.products else ""
    visual = f'<img class="hero-photo" src="{photo}" alt="">' if photo else ""
    st.html(
        '<section class="hero"><div class="hero-content"><h1>Find the right headphones.</h1>'
        '<p>Compare what buyers say about battery life, calls and connection quality before you choose.</p>'
        f'<dl class="hero-stats"><div><dt>{len(catalog.products)}</dt><dd>Headphone models</dd></div>'
        f'<div><dt>{catalog.review_count:,}</dt><dd>Customer reviews</dd></div></dl></div>'
        f'<div class="hero-visual" aria-hidden="true">{visual}</div></section>'
    )

def section(title, description=""):
    paragraph = f"<p>{escape(description)}</p>" if description else ""
    st.html(f'<div class="section-title"><h2>{escape(title)}</h2>{paragraph}</div>')

def product_card(product, *, marker="", detail=""):
    name = escape(model_name(product))
    photo = picture(product["id"])
    kind = "Earbuds" if product["format"] == "Earbuds" else "Headphones"
    thumbnail = (f'<img src="{photo}" alt="{name}">' if photo else
                 '<span class="image-fallback" aria-hidden="true">Audio</span>')
    badge = f'<span class="product-marker {escape(marker.casefold())}">{escape(marker)}</span>' if marker else ""
    extra = f'<div class="product-extra">{escape(detail)}</div>' if detail else ""
    st.html(
        f'<article class="product-card"><div class="product-image">{thumbnail}</div>'
        f'<div class="product-details">{badge}<h3>{name}</h3>'
        f'<p>{kind} · {product["sample_size"]:,} sampled reviews</p>{extra}'
        f'<a href="{model_url(product)}" target="_blank" rel="noopener noreferrer">Amazon listing ↗</a></div></article>'
    )

def evidence_card(item, catalog, key, *, with_product=False):
    product = catalog.products[item.review["product"]]
    categories = [ISSUES[issue][1] for issue in item.topics]
    badges = "".join(f'<span class="category">{escape(label)}</span>' for label in categories)
    name = f'<div class="evidence-model">{escape(model_name(product))}</div>' if with_product else ""
    date = item.review["date"]
    rating = item.review["rating"]
    verification = " · Verified purchase" if item.review["verified"] else ""
    st.html(
        '<article class="evidence">'
        f'{name}<div class="evidence-meta">{date} · {rating:g}/5{verification}</div>'
        f'<div class="evidence-tags">{badges}</div><blockquote>{escape(unescape(item.text))}</blockquote>'
        f'<a href="{model_url(product)}#customerReviews" target="_blank" rel="noopener noreferrer">'
        'Product reviews on Amazon ↗</a></article>'
    )
    state_key = f"arabic_translation_{key}"
    if st.button("Translate to Arabic", key=f"translate_{key}", width="content"):
        with st.spinner("Translating to Arabic… The first local translation may download the model."):
            try:
                st.session_state[state_key] = translate_for_app(unescape(item.text), model_name=model_name(product))
            except TranslationSetupError as error:
                st.session_state[state_key] = ("", str(error), False)
            except (OSError, ImportError, RuntimeError, ValueError):
                st.session_state[state_key] = ("", "", False)
    if state_key in st.session_state:
        result, provider, fallback = st.session_state[state_key]
        if result:
            if fallback:
                st.caption("Gemini is unavailable. Showing the local translation.")
            else:
                st.caption(provider)
            st.html(f'<div class="translation" lang="ar" dir="rtl">{escape(result)}</div>')
        else:
            st.error(provider or "Arabic translation is currently unavailable. The original review is above.")

def alternatives(catalog, seeds, mode="hybrid", limit=3):
    matches = catalog.recommender.suggest(seeds, mode=mode, limit=limit)
    if not matches:
        st.info("There are not enough shared ratings to make a recommendation with this method.")
        return
    for col, row in zip(st.columns(len(matches)), matches):
        with col:
            detail = "Similar product descriptions"
            if row["collaborative"] > 0:
                detail = "Similar descriptions and shared buyer ratings"
            product_card(catalog.products[row["id"]], detail=detail)


# Comparison

def update_comparison():
    st.session_state.selection = (
        st.session_state.compare_a,
        st.session_state.compare_b,
    )

def comparison_table(catalog, products, current_topic, ratings, complaints_only):
    def cell(count, total, model_class):
        if not total:
            return '<td><span class="points-muted">No reviews in this range</span></td>'
        share = count / total * 100
        percent = "&lt;0.1%" if 0 < share < 0.1 else f"{share:.1f}%"
        return (
            f'<td class="points-value-{model_class}"><div class="points-figures">'
            f'<strong>{count:,} / {total:,}</strong><span class="points-muted">{percent}</span></div>'
            f'<div class="points-track" aria-hidden="true"><i style="width:{share:.6f}%"></i></div></td>'
        )

    results = [catalog.topic_totals(product, ratings=ratings, complaints_only=complaints_only)
               for product in products]
    headers = "".join(f'<th scope="col">{escape(model_name(catalog.products[product]))}</th>'
                      for product in products)
    rows = []
    for topic, (_, label, _) in ISSUES.items():
        row_style = ' class="points-selected"' if topic == current_topic else ""
        values = "".join(cell(counts[topic], total, marker)
                         for (counts, total), marker in zip(results, ("a", "b")))
        rows.append(f'<tr{row_style}><th scope="row">{escape(label)}</th>{values}</tr>')
    st.html(
        '<div class="points-wrap"><table class="points-table" aria-label="Review counts by topic">'
        f'<thead><tr><th scope="col">Topic</th>{headers}</tr></thead><tbody>{"".join(rows)}</tbody>'
        '</table></div>'
    )


def show_comparison(catalog):
    hero(catalog)
    models = sorted(catalog.products, key=lambda key: model_name(catalog.products[key]).casefold())
    preferred = [key for key in ("B09KQC7Z4S", "B08DBDSVBC") if key in catalog.products]
    defaults = tuple(dict.fromkeys(preferred + models))[:2]
    saved = st.session_state.setdefault("selection", defaults)
    format_model = lambda key: model_name(catalog.products[key])

    with st.container(key="model_picker", border=True):
        section("Compare two models")
        query = st.text_input("Search models", placeholder="e.g. Sony XM4, Soundcore or earbuds",
                              key="compare_model_query")
        terms = re.findall(r"[^\W_]+", query.casefold())
        matches = models
        if terms:
            searchable_names = {
                key: re.sub(r"[^\w]+", "", f"{item['title']} {item['format']} {key}".casefold())
                for key, item in catalog.products.items()
            }
            matches = [key for key in models if all(term in searchable_names[key] for term in terms)]
            st.caption(f"{len(matches)} matching {'model' if len(matches) == 1 else 'models'}"
                       if matches else "No models match this search. Try a shorter name or another brand.")
        options_a = list(dict.fromkeys([*matches, saved[0]]))
        options_b = list(dict.fromkeys([*matches, saved[1]]))
        first_col, second_col, focus_col = st.columns((2, 2, 1.2), gap="medium")
        with first_col:
            first = st.selectbox("Model A", options_a, index=options_a.index(saved[0]),
                                 format_func=format_model, key="compare_a", on_change=update_comparison)
        with second_col:
            second = st.selectbox("Model B", options_b, index=options_b.index(saved[1]),
                                  format_func=format_model, key="compare_b", on_change=update_comparison)
        with focus_col:
            issue = st.selectbox("Review topic", list(ISSUES), format_func=lambda key: ISSUES[key][1],
                                 key="comparison_issue", index=list(ISSUES).index(st.session_state.get("focus", "battery")),
                                 on_change=lambda: st.session_state.update(focus=st.session_state.comparison_issue))
    first_preview, second_preview = st.columns(2, gap="medium")
    with first_preview:
        product_card(catalog.products[first], marker="A")
    with second_preview:
        product_card(catalog.products[second], marker="B")

    if first == second:
        st.info("Choose a different model in either list to see a side-by-side comparison.")
        return

    section("Point-by-point comparison", "Review counts for the selected models and rating range.")
    bands = {"All ratings": (), "1–3 stars": (1, 2, 3), "4–5 stars": (4, 5)}
    rating_col, mode_col = st.columns(2)
    with rating_col:
        band = st.segmented_control("Review ratings", bands, default="All ratings", key="comparison_ratings")
    with mode_col:
        complaints_only = st.toggle("Show flagged complaints", key="comparison_complaints")
    ratings = bands[band or "All ratings"]
    comparison_table(catalog, (first, second), issue, ratings, complaints_only)
    if complaints_only:
        st.caption("Counts show complaints flagged by the detector. It caught 5 of 28 labeled complaints in the audit, so actual complaint frequency may differ.")
    else:
        st.caption("Each number shows how many reviews mentioned the topic. A review can count under multiple topics.")

    section(f"{ISSUES[issue][1]} in buyer reviews", "Read original excerpts for the highlighted topic.")
    for col, product in zip(st.columns(2, gap="medium"), (first, second)):
        with col:
            st.markdown(f"**{format_model(product)}**")
            entries = catalog.topic_examples(product, issue, ratings=ratings, complaints_only=complaints_only)
            if not entries:
                st.info("No matching excerpts. Try another topic or rating range.")
            for index, item in enumerate(entries):
                evidence_card(item, catalog, f"compare_{product}_{issue}_{index}_{item.review['id']}")

    section("Similar models", "Alternatives based on the two models above.")
    alternatives(catalog, (first, second))


# Search

def show_search(catalog):
    page_intro("Search customer reviews", "Ask about a problem or look for a particular phrase across models.")
    saved = st.session_state.get("last_search", ("", (), (), ""))
    with st.form("search_reviews"):
        query = st.text_input("What do you want to know?", value=saved[0], placeholder="Example: Bluetooth disconnects during calls", key="review_question")
        with st.expander("Filters and Boolean search", expanded=False):
            left, right = st.columns(2)
            with left:
                products = st.multiselect("Filter by model", list(catalog.products), default=list(saved[1]),
                                          format_func=lambda key: model_name(catalog.products[key]), key="search_models")
            with right:
                issues = st.multiselect("Filter by topic", list(ISSUES), default=list(saved[2]),
                                        format_func=lambda key: ISSUES[key][1], key="search_issues")
            expression = st.text_input(
                "Optional Boolean query", value=saved[3], key="review_boolean",
                placeholder='(microphone OR "call quality") AND NOT gaming',
                help="Use uppercase AND, OR and NOT. Put an exact phrase in quotes.",
            )
        submitted = st.form_submit_button("Search reviews", type="primary")
    if submitted:
        st.session_state.last_search = (query, tuple(products), tuple(issues), expression)
    if previous := st.session_state.get("last_search"):
        if not any(previous):
            st.info("Enter a question, choose a filter or use a Boolean query.")
            return
        try:
            results = catalog.search(*previous)
        except ValueError as error:
            st.error(str(error))
            return
        if not results:
            st.info("No reviews matched. Try a shorter query or remove a filter.")
            return
        st.caption(f"Showing {len(results)} matching review excerpts")
        for index, item in enumerate(results):
            evidence_card(item, catalog, f"search_{index}_{item.review['id']}", with_product=True)


# Assistant

def catalog_details(product):
    rating = product["catalog_rating"]
    rating_text = f"{rating:g}/5 in the Amazon snapshot" if rating is not None else "Unavailable"
    return f"{product['format']} · {product['sample_size']:,} sampled reviews · Catalog rating {rating_text}"


def assistant_sources(catalog, state, question):
    if state.intent != "evidence":
        return []
    return [
        (product, issue, excerpt)
        for product in state.products
        for issue in state.issues or (None,)
        for excerpt in catalog.answer_examples(product, question, issue)
    ]


def followup_sources(catalog, state, messages):
    """Keep the last displayed evidence for each requested model and topic."""
    saved = {}
    for _, previous, sources, _ in reversed(messages):
        if previous.intent not in ("evidence", "opinion", "context"):
            continue
        for product, topic, item in sources:
            if product in state.products and (not state.issues or topic in state.issues):
                saved.setdefault((product, topic), []).append(item)
        if saved:
            break
    result = []
    for product in state.products:
        topics = state.issues or tuple(topic for key, topic in saved if key == product and topic)
        if not topics:
            topics = ("mic", "battery", "comfort", "sound")
        for topic in topics:
            items = saved.get((product, topic))
            if items is None:
                items = catalog.topic_examples(product, topic, limit=1)
            result.extend((product, topic, item) for item in items)
    return result


def show_assistant(catalog):
    def topic_label(issue):
        return ISSUES[issue][1] if issue else "Buyer review"

    page_intro("Ask Before You Buy", "Compare buyer experiences, look up product details or find a similar model.")
    starting = list(dict.fromkeys(st.session_state.get("selection", ())))
    previous = st.session_state.get("assistant_models", starting)
    choices = st.multiselect(
        "Models in this conversation", list(catalog.products), default=previous, max_selections=2,
        format_func=lambda key: model_name(catalog.products[key]), key="chat_choices",
        placeholder="Choose up to two models",
    )
    st.session_state.assistant_models = choices
    st.caption("Try “Compare the specs”, “How are the calls?” or “What about the second model’s battery?”")
    if st.button("Clear conversation", key="reset_chat"):
        st.session_state.review_turns = []
        st.session_state.frame = Frame(tuple(choices))
        st.session_state.chat_basis = tuple(choices)

    messages = st.session_state.setdefault("review_turns", [])
    prompt = st.chat_input("Ask about the selected headphones", max_chars=500)
    if prompt and prompt.strip():
        selection = tuple(choices)
        prior = st.session_state.get("frame", Frame())
        if st.session_state.get("chat_basis") != selection:
            prior = Frame(selection)
        names = {key: model_name(product) for key, product in catalog.products.items()}
        state = advance(prior, prompt, selection, catalog.products, product_names=names)
        st.session_state.chat_basis = selection
        st.session_state.frame = state
        sources = (followup_sources(catalog, state, messages) if state.intent in ("opinion", "context")
                   else assistant_sources(catalog, state, prompt))

        history = [{"question": q, "resolved_models": [names.get(k, k) for k in previous.products],
                    "answer": answer[:700]} for q, previous, _, answer in messages[-4:]]
        def grounded_summary(records, **kwargs):
            return summarize_reviews(records, selected_models=[names[key] for key in selection],
                                     conversation=history, **kwargs)

        if state.intent == "general":
            summary = answer_general_question(prompt.strip(), selected_models=[names[key] for key in selection],
                conversation=[{"question": q, "answer": answer[:700]} for q, _, _, answer in messages[-4:]])
        elif state.intent in ("opinion", "context"):
            records = [
                (names[product], topic_label(topic), unescape(item.text))
                for product, topic, item in sources
            ]
            if state.intent == "context":
                records += [(names[key], "Catalog listing", catalog_details(catalog.products[key]) + "\n" +
                             unescape(catalog.products[key]["specs"])[:2400]) for key in state.products]
            summary = grounded_summary(records, source_kind=state.intent, question=prompt.strip())
        elif state.intent == "details":
            summary = grounded_summary([
                (names[key], "Catalog listing", catalog_details(catalog.products[key]) + "\n" +
                 unescape(catalog.products[key]["specs"])[:2400])
                for key in state.products
            ], source_kind="catalog", question=prompt.strip())
        else:
            summary = grounded_summary([
                (names[product], topic_label(topic), unescape(item.text))
                for product, topic, item in sources
            ], question=prompt.strip())
        messages.append((prompt.strip(), state, sources, summary))

    with st.chat_message("assistant"):
        st.write("Hi, I’m Audio Scout! I can compare your selected headphones, explain their features, "
                 "summarize buyer reviews, suggest alternatives and help you choose. "
                 "Select up to two models and ask me anything about them or the app.")

    for turn, (question, state, sources, summary) in enumerate(messages):
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"):
            if state.intent == "general":
                st.write(summary or "I can help with headphones and the Before You Buy app. What would you like to know?")
                continue
            if state.intent == "catalog":
                st.write(f"This catalog contains {len(catalog.products):,} headphone and earbud models, "
                         f"{catalog.review_count:,} buyer reviews and {catalog.rating_count:,} shared-buyer ratings.")
                st.write("Choose up to two models and ask for specs, buyer experiences on a topic or similar models. "
                         "You can say “first model”, “second model” or “both models” in a follow-up.")
                st.markdown("[Amazon Reviews ’23 dataset](https://amazon-reviews-2023.github.io/)")
                continue
            if state.intent == "availability":
                st.write("The local catalog has no live prices or stock. Open a listing for current information.")
                for key in state.products:
                    st.link_button(model_name(catalog.products[key]), model_url(catalog.products[key]))
                continue
            if not state.products:
                st.write("Choose at least one model above so I can look up its reviews.")
                continue
            if state.intent == "alternatives":
                st.write("These alternatives are based on product descriptions and available buyer ratings.")
                alternatives(catalog, state.products, limit=2)
                continue
            if state.intent == "details":
                if summary:
                    st.caption("Gemini summary of the catalog listings below")
                    st.text(summary)
                for number, key in enumerate(state.products, 1):
                    product = catalog.products[key]
                    st.markdown(f"**[{number}] {model_name(product)}**")
                    st.write(catalog_details(product))
                    with st.expander(f"Listing details for {model_name(product)}"):
                        st.text(unescape(product["specs"]) or "No description in the downloaded listing.")
                        st.link_button("Open Amazon listing", model_url(product))
                continue
            if not sources:
                st.write("I couldn’t find a buyer review that answers this. Try a feature or use case such as calls, commuting or exercise.")
                continue
            if state.intent == "opinion" and not summary:
                st.write("An opinion is unavailable right now. The excerpts below describe individual experiences.")
            if summary:
                st.caption("Gemini summary of the excerpts below")
                st.text(summary)
            available = {(product, issue) for product, issue, _ in sources}
            for product in state.products:
                missing = [ISSUES[issue][1] for issue in state.issues if (product, issue) not in available]
                if missing:
                    st.caption(f"{model_name(catalog.products[product])} · No excerpts for " + ", ".join(missing))
            for number, (product, issue, item) in enumerate(sources, 1):
                source = f"[{number}] " if summary else ""
                st.markdown(f"**{source}{model_name(catalog.products[product])} · {topic_label(issue)}**")
                evidence_card(item, catalog, f"chat_{turn}_{product}_{issue}")
            if state.intent == "context" and summary:
                for number, key in enumerate(state.products, len(sources) + 1):
                    with st.expander(f"[{number}] Listing · {model_name(catalog.products[key])}"):
                        st.write(catalog_details(catalog.products[key]))
                        st.text(unescape(catalog.products[key]["specs"]))


# Interface styles

APP_STYLE = r"""
:root {
  --ink: #15213d;
  --muted: #566480;
  --line: #dde5f1;
  --surface: #fff;
  --accent: #4356c7;
  --accent-2: #087766;
  --shadow: 0 8px 24px #2039670b;
}

[data-testid="stAppViewContainer"] {
  background: radial-gradient(ellipse at 50% 0, #e8efff 0, #f5f8fe 25rem, #f7f9fc 46rem);
}
[data-testid="stHeader"] { background: transparent; height: 0; }
[data-testid="stToolbar"] { display: none; }
[data-testid="stMainBlockContainer"], .block-container {
  max-width: 1200px;
  padding: 1.45rem 2rem 4rem;
}

.masthead {
  display: flex; align-items: center; justify-content: space-between; gap: .75rem;
  padding: .25rem 0 .7rem;
}
.brand { display: flex; align-items: center; gap: .65rem; font-weight: 800; font-size: 1.2rem; letter-spacing: -.035em; }
.brand-icon {
  display: grid; place-items: center; width: 35px; height: 35px; flex: 0 0 35px;
  border-radius: 11px; background: linear-gradient(145deg, #3043b4, #6877e0);
  color: #fff; font-size: .9rem; box-shadow: 0 5px 12px #4356c745;
}
.masthead .source-link { color: #41516e; text-decoration: none; font-size: .8rem; font-weight: 650; text-align: right; }
.masthead .source-link:hover { color: var(--accent); text-decoration: underline; }
.st-key-route { border-top: 1px solid var(--line); padding-top: .75rem; }
.st-key-route [role="group"] { flex-wrap: wrap; }

.hero, .page-intro, .product-card, .points-wrap, .translation {
  animation: surface-in .32s ease-out both;
}
.hero {
  display: grid; grid-template-columns: minmax(0, 1.3fr) minmax(0, .7fr);
  min-height: 254px; overflow: hidden; isolation: isolate; margin: 0;
  border: 1px solid #233d72; border-radius: 24px;
  background: linear-gradient(112deg, #14203b 5%, #21386b 100%);
  box-shadow: 0 12px 25px #20396924;
}
.hero-content { align-self: center; padding: 2rem 2.4rem; }
.hero h1, .page-intro h1 {
  margin: 0 0 .55rem; padding: 0; line-height: 1.07; letter-spacing: -.055em; font-weight: 800;
}
.hero h1 { color: #fff; font-size: clamp(2rem, 4.8vw, 3.65rem); max-width: 13ch; }
.hero p, .page-intro p { margin: 0; max-width: 32rem; font-size: .99rem; line-height: 1.6; }
.hero p { color: #d9e4fb; }
.hero-stats { display: flex; flex-wrap: wrap; gap: .7rem 1.2rem; margin: 1.1rem 0 0; }
.hero-stats > div { display: flex; align-items: baseline; gap: .45rem; }
.hero-stats > div + div { padding-left: 1.15rem; border-left: 1px solid #6c82ad; }
.hero-stats dt { color: #fff; font-size: 1.15rem; font-weight: 800; }
.hero-stats dd { color: #d1dffc; margin: 0; font-size: .76rem; font-weight: 580; }
.hero-visual {
  min-width: 0; position: relative; display: grid; place-items: center;
  background: radial-gradient(ellipse at 52% 45%, #fff 0, #edf4ff 44%, #c7d7f4 100%);
  border-left: 1px solid #7992c9;
}
.hero-visual::before, .hero-visual::after {
  content: ""; position: absolute; border: 1px solid #879ec473;
  border-radius: 50%; width: min(76%, 254px); aspect-ratio: 1; pointer-events: none;
}
.hero-visual::after { width: min(64%, 215px); border-color: #879ec44c; }
.hero-photo {
  width: min(72%, 241px); height: 238px; object-fit: contain;
  mix-blend-mode: multiply; transform: rotate(-10deg) translateY(2px); z-index: 1;
  transition: transform .42s cubic-bezier(.2,.7,.25,1);
}
.page-intro {
  background: var(--surface); border: 1px solid var(--line); border-radius: 20px;
  padding: 1.4rem 1.65rem; box-shadow: var(--shadow);
}
.page-intro h1 { color: var(--ink); font-size: clamp(1.75rem, 4vw, 2.7rem); }
.page-intro p { color: var(--muted); }

.section-title { margin: .68rem 0 -.15rem; }
.section-title h2 { color: var(--ink); padding: 0; margin: 0; font-size: 1.38rem; letter-spacing: -.034em; font-weight: 760; }
.section-title p { color: var(--muted); margin: .26rem 0 0; line-height: 1.5; font-size: .88rem; }
[data-testid="stLayoutWrapper"]:has(> .st-key-model_picker) {
  background: var(--surface); border-color: var(--line); border-radius: 18px; box-shadow: var(--shadow);
}
.st-key-model_picker .section-title { margin-top: .08rem; }
.st-key-compare_model_query [data-baseweb="input"] {
  background: #f3f6fd; border-color: #d9e3f5; border-radius: 10px;
  transition: background-color .18s ease, box-shadow .18s ease;
}
.st-key-compare_model_query [data-baseweb="input"]:focus-within {
  background: #fff; box-shadow: 0 0 0 3px #4356c722;
}

.product-card {
  display: flex; align-items: center; min-height: 120px; gap: .85rem; padding: .85rem;
  background: var(--surface); border: 1px solid var(--line); border-radius: 17px; box-shadow: var(--shadow);
  transition: transform .2s ease, box-shadow .2s ease, border-color .2s ease;
}
.product-image {
  flex: 0 0 89px; height: 89px; display: grid; place-items: center; box-sizing: border-box;
  background: #f3f6fc; border: 1px solid #ecf1f8; border-radius: 12px; overflow: hidden;
}
.product-image img { display: block; width: 100%; height: 100%; object-fit: contain; padding: .26rem; mix-blend-mode: multiply; }
.image-fallback { font-size: .75rem; color: var(--muted); }
.product-details { min-width: 0; }
.product-details h3 { color: var(--ink); margin: .2rem 0 .17rem; padding: 0; font-size: 1rem; line-height: 1.25; overflow-wrap: anywhere; }
.product-details p, .product-extra { color: var(--muted); margin: 0; font-size: .76rem; line-height: 1.45; }
.product-extra { margin-top: .18rem; }
.product-details a, .evidence a { display: inline-block; color: #3648aa; margin: .36rem 0 0; font-size: .77rem; font-weight: 650; text-decoration: none; }
.product-details a:hover, .evidence a:hover { text-decoration: underline; }
.product-marker { display: inline-grid; place-items: center; width: 22px; height: 22px; border-radius: 7px; font-size: .69rem; font-weight: 750; }
.product-marker.a { background: #edf0ff; color: #3546ad; }
.product-marker.b { background: #dcf2ed; color: #076d5e; }

.points-wrap {
  overflow-x: auto; border: 1px solid var(--line); border-radius: 16px; background: var(--surface);
  box-shadow: var(--shadow);
}
.points-table { width: 100%; min-width: 360px; border-collapse: collapse; table-layout: fixed; }
.points-table th, .points-table td { padding: .74rem .9rem; text-align: left; vertical-align: top; overflow-wrap: anywhere; }
.points-table thead { background: #edf2fb; color: #253a5a; }
.points-table thead th:first-child { width: 26%; }
.points-table tbody tr + tr { border-top: 1px solid var(--line); }
.points-table tbody th { color: var(--ink); font-weight: 630; }
.points-table tbody tr { transition: background-color .18s ease; }
.points-table .points-selected { background: #edf3ff; }
.points-table strong { font-variant-numeric: tabular-nums; }
.points-figures { display: flex; align-items: baseline; justify-content: space-between; flex-wrap: wrap; gap: .1rem .5rem; }
.points-muted { color: #4f6079; font-size: .83rem; font-variant-numeric: tabular-nums; }
.points-track { height: 4px; overflow: hidden; border-radius: 4px; margin-top: .32rem; background: #e9eef6; }
.points-track i { display: block; height: 100%; border-radius: inherit; }
.points-value-a .points-track i { background: #5367d9; }
.points-value-b .points-track i { background: #0f8c79; }

.evidence { padding: .85rem 1rem; background: var(--surface); border: 1px solid var(--line); border-radius: 14px; overflow-wrap: anywhere; }
.evidence-model { font-weight: 730; font-size: .9rem; margin-bottom: .19rem; }
.evidence-meta { font-size: .74rem; color: #4f5c7b; }
.evidence-tags { display: flex; flex-wrap: wrap; gap: .25rem; padding: .35rem 0 0; }
.category { background: #edf1ff; color: #3546a0; padding: .15rem .43rem; border-radius: 5px; font-size: .67rem; font-weight: 650; }
.evidence blockquote { border-left: 3px solid #a7b6ef; margin: .4rem 0; padding: .16rem .62rem; color: var(--ink); font-size: .94rem; line-height: 1.5; }
.translation {
  background: #edf2ff; color: #22345a; padding: .7rem .85rem; text-align: right;
  border-radius: 10px; overflow-wrap: anywhere; font-family: "Segoe UI", Tahoma, sans-serif;
}

@keyframes surface-in {
  from { opacity: .78; transform: translateY(5px); }
  to { opacity: 1; transform: translateY(0); }
}
@media (hover: hover) and (pointer: fine) {
  .hero:hover .hero-photo { transform: rotate(-7deg) translateY(-2px) scale(1.03); }
  .product-card:hover { transform: translateY(-2px); border-color: #bfcbed; box-shadow: 0 12px 27px #253d7517; }
  .points-table tbody tr:not(.points-selected):hover { background: #f6f8fc; }
}
@media (max-width: 720px) {
  [data-testid="stMainBlockContainer"], .block-container { padding: 1rem .85rem 3rem; }
  .masthead .source-link { font-size: .7rem; }
  .brand { font-size: 1rem; }
  .hero-stats { gap: .5rem .75rem; }
  .hero-stats > div + div { padding-left: .75rem; }
  .hero-stats dd { font-size: .71rem; }
  .product-image { flex-basis: 67px; height: 67px; }
  .product-card { min-height: 94px; }
  .points-table th, .points-table td { padding: .6rem .52rem; font-size: .82rem; }
}
@media (max-width: 620px) {
  .hero { grid-template-columns: 1fr; min-height: 0; }
  .hero-content { padding: 1.35rem 1.2rem; }
  .hero-visual { min-height: 128px; border-left: 0; border-top: 1px solid #a7b9e0; }
  .hero-visual::before { width: 122px; }
  .hero-visual::after { width: 100px; }
  .hero-photo { width: 118px; height: 112px; }
}
@media (prefers-reduced-motion: reduce) {
  .hero, .page-intro, .product-card, .points-wrap, .translation { animation: none; }
  .hero-photo, .product-card, .points-table tbody tr, .st-key-compare_model_query [data-baseweb="input"] { transition: none; }
  .hero:hover .hero-photo { transform: rotate(-10deg) translateY(2px); }
  .product-card:hover { transform: none; }
}

"""


# Application entry point

@st.cache_resource(show_spinner="Indexing the local review catalog…")
def load_catalog():
    return Catalog(train_models=False)


def main():
    st.set_page_config(page_title="Before You Buy", page_icon="🎧", layout="wide")
    st.html(f"<style>{APP_STYLE}</style>")
    masthead()
    if not all((DATA_DIR / name).is_file() for name in CSV_FILES):
        st.error("The three CSV files are missing. See the setup instructions in README.md.")
        st.stop()
    try:
        catalog = load_catalog()
    except (OSError, ValueError, KeyError):
        st.error("The local review files could not be read. Restore the dataset files and reload the page.")
        st.stop()
    routes = {
        "Compare": show_comparison,
        "Search reviews": show_search,
        "Ask the assistant": show_assistant,
    }
    route = st.segmented_control(
        "Navigation", list(routes), default="Compare", key="route", label_visibility="collapsed",
    )
    routes[route or "Compare"](catalog)

if __name__ == "__main__":
    main()
