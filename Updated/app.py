"""Before You Buy — the Streamlit application entry point."""
import base64
from html import escape, unescape
from pathlib import Path
import re

import streamlit as st
from resources.sentiment import LABELS, clean_text, fit_deployed

from resources.engine import Catalog, CSV_FILES, DATA_DIR, Frame, ISSUES, DURATION_QUESTION, advance, answer_general_question, normalize_arabic, summarize_reviews, translate_for_app


# Shared interface components

ROOT = Path(__file__).resolve().parent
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
        with st.spinner("Translating to Arabic…"):
            try:
                st.session_state[state_key] = translate_for_app(unescape(item.text), model_name=model_name(product))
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
            st.error("Arabic translation is currently unavailable. The original review is above.")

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


def listing_highlights(product):
    """Extract short, attributable feature statements from the listing."""
    text = unescape(product["specs"])
    sentences = re.split(r"(?<=[.!?;])\s+|\s+[•|]\s+", text)
    patterns = (r"battery|playtime|charging|hours", r"noise cancel|noise cancell|isolation|ambient",
                r"call|microphone|voice|speak.to.chat", r"bluetooth|wireless|connect",
                r"comfort|weight|fold|ear ?pads|sound|driver")
    found = []
    for pattern in patterns:
        candidates = [sentence.strip() for sentence in sentences
                      if re.search(pattern, sentence, re.I) and 12 <= len(sentence.strip()) <= 300]
        if candidates and candidates[0] not in found:
            found.append(candidates[0])
    return found[:3]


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


def assistant_listing_sources(catalog, products):
    return [
        (model_name(catalog.products[key]), "Catalog listing",
         catalog_details(catalog.products[key]) + "\n" + unescape(catalog.products[key]["specs"])[:1600])
        for key in products
    ]


CHAT_REPLIES = {
    "identity": ("I’m Audio Scout, the headphone guide for Before You Buy. I can explain features, answer questions, and compare the models you select.",
                 "أنا Audio Scout، مساعد السماعات في Before You Buy. أقدر أشرح لك الميزات، أجاوب على أسئلتك، وأقارن الموديلات اللي تختارها."),
    "greeting": ("Hi! What would you like to know? I can compare headphones, explain features, or help you choose.",
                 "أهلاً! تحب تعرف إيه؟ أقدر أقارن لك السماعات أو أوضّح ميزاتها وأساعدك تختار."),
    "help": ("Yes. What’s your question? For example, ask which model is better for calls or what noise cancellation does.",
             "أكيد. إيه سؤالك؟ مثلاً اسألني أنهي موديل أنسب للمكالمات أو إيه هو عزل الضوضاء."),
    "thanks": ("You’re welcome!", "العفو!"),

}


def localized_reply(question, pair):
    return pair[bool(re.search(r"[\u0621-\u064a]", question))]


HEADPHONE_GUIDE = (
    (r"\b(?:anc|active noise cancel\w*)\b|عزل الضوضاء",
     ("Active noise cancellation uses microphones to detect outside noise and generates a sound wave to reduce it. It usually works best on steady sounds, like an airplane engine.",
      "عزل الضوضاء النشط بيستخدم ميكروفونات عشان يلقط الصوت الخارجي، وبيولّد موجة تقلله. بيشتغل أحسن مع الأصوات الثابتة زي صوت محرك الطيارة.")),
    (r"\b(?:multipoint|multi-point)\b|اتصال متعدد",
     ("Bluetooth multipoint lets headphones stay connected to two devices, such as a laptop and phone. For example, you can take a phone call while your laptop stays paired.",
      "الاتصال المتعدد بالبلوتوث بيخلّي السماعة متصلة بجهازين، زي اللابتوب والموبايل. تقدر تستقبل مكالمة من الموبايل واللابتوب يفضل متصل.")),
    (r"\b(?:audio )?codecs?\b|ترميز الصوت",
     ("A Bluetooth audio codec determines how your device compresses sound and how your headphones decode it. Both devices need to support the same codec to use it.",
      "ترميز صوت البلوتوث بيحدد إزاي جهازك يضغط الصوت وإزاي السماعة تفكّه. الجهاز والسماعة لازم يدعموا نفس الترميز عشان يستخدموه.")),
    (r"\bbluetooth\b|البلوتوث",
     ("Bluetooth sends audio wirelessly over short distances. To listen, pair the headphones with your phone or computer, then choose them as the audio output.",
      "البلوتوث بينقل الصوت لاسلكياً لمسافات قصيرة. اربط السماعة بالموبايل أو الكمبيوتر، وبعدها اختارها كمخرج للصوت.")),
)


def headphone_explanation(question):
    """Return a direct local reply for a recognized audio concept."""
    return next((localized_reply(question, answer) for pattern, answer in HEADPHONE_GUIDE
                 if re.search(pattern, question, re.I)), "")


LISTED_BATTERY_HOURS = re.compile(
    r"\b(?P<maximum>up to\s+)?(?P<hours>\d+(?:\.\d+)?)\s*[- ]?hours?"
    r"(?:\s+of)?\s+(?:battery life|playtime|listening time)\b", re.I,
)


def catalog_battery_answer(catalog, state, question, review_count):
    if "battery" not in state.issues or not DURATION_QUESTION.search(normalize_arabic(question)):
        return ""
    if re.search(r"\b(?:buyers?|reviewers?|reviews?)\b|المراجعات", question, re.I):
        return ""
    replies = []
    for number, key in enumerate(state.products, review_count + 1):
        model = catalog.products[key]
        estimate = LISTED_BATTERY_HOURS.search(model["specs"])
        if not estimate:
            continue
        hours = estimate["hours"]
        upper = bool(estimate["maximum"])
        replies.append(localized_reply(question, (
            f"The {model_name(model)} listing says {'up to ' if upper else ''}{hours} hours of battery life [{number}].",
            f"صفحة {model_name(model)} بتذكر {'حتى ' if upper else ''}{hours} ساعة للبطارية [{number}].",
        )))
    return " ".join(replies)


def show_assistant(catalog):
    def topic_label(issue):
        return ISSUES[issue][1] if issue else "Buyer review"

    page_intro("Ask Audio Scout", "Get headphone advice, compare models, or ask a follow-up.")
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
    prompt = st.chat_input("Ask Audio Scout a question", max_chars=500)
    if prompt and prompt.strip():
        selection = tuple(choices)
        prior = st.session_state.get("frame", Frame())
        if st.session_state.get("chat_basis") != selection:
            prior = Frame(selection)
        names = {key: model_name(product) for key, product in catalog.products.items()}
        state = advance(prior, prompt, selection, catalog.products, product_names=names)
        st.session_state.chat_basis = selection
        if state.intent not in CHAT_REPLIES and state.intent != "general":
            st.session_state.frame = state
        sources = (followup_sources(catalog, state, messages) if state.intent in ("opinion", "context")
                   else assistant_sources(catalog, state, prompt))

        summary = ""
        if state.intent == "general" and not headphone_explanation(prompt):
            with st.spinner("Answering…"):
                summary = answer_general_question(
                    prompt.strip(), selected_models=[names[key] for key in selection],
                    conversation=[{"question": q, "answer": answer[:700]} for q, _, _, answer in messages[-4:]])
        elif state.intent in ("evidence", "details", "priority", "opinion", "context"):
            listings = assistant_listing_sources(catalog, state.products)
            evidence = [(names[product], topic_label(topic), unescape(item.text))
                        for product, topic, item in sources]
            history = [
                {"question": q, "resolved_models": [names.get(k, k) for k in previous_state.products],
                 "task": previous_state.intent, "answer": answer[:700]}
                for q, previous_state, _, answer in messages[-4:]
            ]
            with st.spinner("Preparing an answer…"):
                summary = summarize_reviews(evidence if state.intent == "opinion" else evidence + listings,
                    source_kind="catalog" if state.intent == "details" else state.intent if state.intent in ("opinion", "context") else "mixed",
                    question=prompt.strip(), selected_models=[names[key] for key in selection],
                    conversation=history)
        messages.append((prompt.strip(), state, sources, summary))

    with st.chat_message("assistant"):
        st.write("Hi, I’m Audio Scout! I can compare your selected headphones, explain their features, "
                 "summarize buyer reviews, suggest alternatives and help you choose. "
                 "Select up to two models and ask me anything about them or the app.")

    for turn, (question, state, sources, summary) in enumerate(messages):
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"):
            if state.intent in CHAT_REPLIES:
                st.write(localized_reply(question, CHAT_REPLIES[state.intent]))
                continue
            if state.intent == "general":
                explanation = headphone_explanation(question)
                if explanation:
                    st.caption("Headphone guide")
                    st.write(explanation)
                elif summary:
                    st.caption("Gemini answer")
                    st.text(summary)
                else:
                    st.write(localized_reply(question, (
                        "Gemini couldn’t answer just now. You can still ask me about battery life, calls, or the other headphone features.",
                        "Gemini ما قدرش يرد دلوقتي. تقدر تسألني عن البطارية أو المكالمات أو أي ميزة في السماعات.",
                    )))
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
            if state.intent in ("details", "priority"):
                if summary:
                    st.caption("Gemini answer from product listings")
                    st.text(summary)
                if state.intent == "priority" and not summary:
                    st.write("The best choice depends on your priorities. What matters most: calls, comfort, battery or sound?")
                for number, key in enumerate(state.products, 1):
                    product = catalog.products[key]
                    st.markdown(f"**[{number}] {model_name(product)}**")
                    st.write(catalog_details(product))
                    if not summary:
                        highlights = listing_highlights(product)
                        if highlights:
                            st.caption("Highlights from the product listing")
                            for highlight in highlights:
                                st.write("• " + highlight)
                    with st.expander(f"Listing details for {model_name(product)}"):
                        st.text(unescape(product["specs"]) or "No description in the downloaded listing.")
                        st.link_button("Open Amazon listing", model_url(product))
                continue
            listing_answer = catalog_battery_answer(catalog, state, question, len(sources)) if not summary else ""
            if not sources and not summary and not listing_answer:
                st.write("I couldn’t find a buyer review that answers this. Try a feature or use case such as calls, commuting or exercise.")
                continue
            if summary:
                st.caption("Gemini answer with sources")
                st.text(summary)
            elif state.intent == "opinion" and sources:
                st.write("I can’t generate an opinion right now. The excerpts below are the available evidence; "
                         "they describe individual experiences, so a wider conclusion would be uncertain.")
            elif listing_answer:
                st.caption("Answer from product listings")
                st.text(listing_answer)
            available = {(product, issue) for product, issue, _ in sources}
            for product in state.products:
                missing = [ISSUES[issue][1] for issue in state.issues if (product, issue) not in available]
                if missing:
                    st.caption(f"{model_name(catalog.products[product])} · No excerpts for " + ", ".join(missing))
            for number, (product, issue, item) in enumerate(sources, 1):
                source = f"[{number}] " if summary or listing_answer else ""
                st.markdown(f"**{source}{model_name(catalog.products[product])} · {topic_label(issue)}**")
                evidence_card(item, catalog, f"chat_{turn}_{product}_{issue}")
            if (summary and state.intent != "opinion") or listing_answer:
                with st.expander("Product listing sources"):
                    for number, key in enumerate(state.products, len(sources) + 1):
                        product = catalog.products[key]
                        st.markdown(f"**[{number}] {model_name(product)}**")
                        st.text(unescape(product["specs"]) or "No description in the downloaded listing.")
                        st.link_button("Open Amazon listing", model_url(product))


# Application entry point

@st.cache_resource(show_spinner="Preparing the sentiment model…")
def load_sentiment_model():
    return fit_deployed()


def show_sentiment(_catalog):
    page_intro("Review sentiment", "See the overall tone of an English headphone review from its text.")
    with st.form("sentiment_form"):
        review = st.text_area(
            "Review text", max_chars=5000, height=150,
            placeholder="The sound is clear and the battery lasts all day.",
        )
        submitted = st.form_submit_button("Analyze sentiment", type="primary")
    if not submitted:
        return
    if len(re.findall(r"[a-z]+", clean_text(review), flags=re.I)) < 3:
        st.info("Enter an English review with at least three words.")
        return
    with st.spinner("Analyzing the review…"):
        prediction = int(load_sentiment_model().predict([review])[0])
    st.metric("Predicted sentiment", LABELS[prediction])
    st.caption("Tone is estimated from the text. Neutral can include reviews with both praise and criticism.")


@st.cache_resource(show_spinner="Indexing the local review catalog…")
def load_catalog():
    return Catalog(train_models=False)


def main():
    st.set_page_config(page_title="Before You Buy", page_icon="🎧", layout="wide")
    style = (ROOT / "resources" / "style.css").read_text(encoding="utf-8")
    st.html(f"<style>{style}</style>")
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
        "Review sentiment": show_sentiment,
    }
    route = st.segmented_control(
        "Navigation", list(routes), default="Compare", key="route", label_visibility="collapsed",
    )
    routes[route or "Compare"](catalog)


if __name__ == "__main__":
    main()
