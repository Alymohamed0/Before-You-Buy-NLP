from pathlib import Path
from html import unescape
import json
import re
from PIL import Image
from streamlit.testing.v1 import AppTest
from resources import engine
from resources.engine import Catalog, ISSUES, rule_labels

ROOT=Path.cwd()
c=Catalog(train_models=False)
def check(name, condition):
    assert condition, name
    print("PASS",name,flush=True)
data=json.loads((ROOT.parent/"data/validation/report.json").read_text(encoding="utf-8"))["dataset"]
check("Report and working catalog agree",len(c.products)==data["products"]==78 and c.review_count==data["reviews"] and c.rating_count==data["ratings"])
check("No transmitter, USB dongle or duplicate default-model colorway in the catalog",
      not {"B0B5J7MLTS", "B0C33Z5X4B", "B07NXDPLJ9"}.intersection(c.products))
uids=[r["id"] for reviews in c.reviews_for.values() for r in reviews]
check("Review IDs unique",len(uids)==len(set(uids)))
for model, product in c.products.items():
    assert len(c.reviews_for[model]) == product["sample_size"] > 0
    for topic in ISSUES:
        rows = c.topic_examples(model, topic)
        assert len(rows) <= 2 and len({item.review["id"] for item in rows}) == len(rows)
        assert all(item.review["product"] == model and topic in item.topics
                   and item.text in item.review["text"] for item in rows)
    with Image.open(ROOT.parent/"assets/product_images"/(model+".jpg")) as image:
        image.verify()
check("All 468 model/topic combinations preserve source, variant and distinct buyers; 78 photos decode", True)
samples={
 "After a month the earpads started peeling.": {"durability"},
 "My previous headphones broke suddenly.": set(),
 "I have no issues with the microphone.": set(),
 "The case will not charge.": {"battery"},
 "The plastic hinge cracked.": {"durability"},
 "It dies not reduce noises in my home.": set(),
 "If they die, you can plug them in for 10-15 minutes.": set(),
 "I kept them, but I returned the Bose 700 because those were uncomfortable.": set(),
 "The app can adjust if your connection cuts in and out.": set(),
 "My first Bose headset broke at the hinges after a few years so hopefully this one will last.": set(),
}
for text,labels in samples.items(): assert set(rule_labels(text))==labels, (text,rule_labels(text))
check("Common complaints, negations and negative references to other products",True)

engine.gemini_key = lambda: None  # Exercise deterministic local fallbacks in the release test.
a=AppTest.from_file("app.py",default_timeout=95).run()
def markup():
    return unescape(" ".join(x.proto.body for x in a.get("html")))
def route(name):
    a.get("button_group")[0].set_value(name).run()
    assert not a.exception
check("Application launches with all four routes",
      not a.exception and a.get("button_group")[0].options==["Compare","Search reviews","Ask the assistant","Review sentiment"])
check("Comparison shows real exact-variant sample sizes and topic evidence",
      "296 sampled reviews" in markup() and "151 sampled reviews" in markup()
      and "Battery & charging in buyer reviews" in markup()
      and "Product reviews on Amazon" in markup() and "Complaint mentions" not in markup())
a.get("button_group")[1].set_value("1–3 stars").run()
low_ratings = re.findall(r'evidence-meta">[^<]*? · ([1-5])/5', markup())
check("Comparison filters to low ratings using the original star values",
      low_ratings and set(low_ratings) <= {"1", "2", "3"})
a.get("button_group")[1].set_value("4–5 stars").run()
high_ratings = re.findall(r'evidence-meta">[^<]*? · ([1-5])/5', markup())
check("Comparison filters to high ratings using the original star values",
      high_ratings and set(high_ratings) <= {"4", "5"})
a.get("button_group")[1].set_value("All ratings").run()
a.selectbox(key="comparison_issue").set_value("durability").run()
check("Priority updates evidence and comparison", "Build & durability" in markup() and "in buyer reviews" in markup() and not a.exception)
a.selectbox(key="compare_b").set_value("B09KQC7Z4S").run()
check("Same product feedback",any("different model" in x.value for x in a.info))
a.selectbox(key="compare_b").set_value("B08DBDSVBC").run()
check("Similar options exclude both selected products",all(x["id"] not in {"B09KQC7Z4S","B08DBDSVBC"} for x in c.recommender.suggest(("B09KQC7Z4S","B08DBDSVBC"),limit=3)))
target=next(button for button in a.button if button.label=="Translate to Arabic")
target.click().run(timeout=120)
check("Real local Arabic translation",not a.exception and not a.error and bool(re.search(r'lang="ar" dir="rtl">[^<]*[\u0600-\u06ff]',markup())))
route("Search reviews")
next(button for button in a.button if button.label == "Search reviews").click().run()
check("Blank search feedback", any("Enter a question" in x.value for x in a.info))
a.text_input(key="review_question").set_value("Bluetooth disconnects during calls")
next(button for button in a.button if button.label == "Search reviews").click().run()
check("Natural-language search shows actual review excerpts",any("matching review excerpts" in x.value for x in a.caption))
a.text_input(key="review_question").set_value("")
a.text_input(key="review_boolean").set_value('((microphone OR "call quality") AND NOT gaming)')
next(button for button in a.button if button.label == "Search reviews").click().run()
check("Boolean OR, AND, NOT and phrase search",not a.error and "Product reviews on Amazon" in markup())
a.text_input(key="review_boolean").set_value("bluetooth AND (")
next(button for button in a.button if button.label == "Search reviews").click().run()
check("Invalid Boolean query shows feedback without an exception",bool(a.error) and not a.exception)
a.text_input(key="review_boolean").set_value("")
a.text_input(key="review_question").set_value("xyzzzzqjklb")
next(button for button in a.button if button.label == "Search reviews").click().run()
check("No-result state",any("No reviews matched" in x.value for x in a.info))
a.text_input(key="review_question").set_value("")
a.multiselect(key="search_issues").set_value(["mic"])
next(button for button in a.button if button.label == "Search reviews").click().run()
check("Topic-only search includes original reviews without requiring a detected complaint",
      "Microphone" in markup() and "Product reviews on Amazon" in markup())
route("Ask the assistant")
a.chat_input[0].set_value("How is the microphone on calls?").run()
check("Assistant uses selected models",a.session_state.frame.issues==("mic",) and len(a.session_state.frame.products)==2 and "Product reviews on Amazon" in markup())
a.chat_input[0].set_value("Only the first model. What about battery?").run()
check("Assistant carries model and switches issue",a.session_state.frame.products==("B09KQC7Z4S",) and a.session_state.frame.issues==("battery",))
a.chat_input[0].set_value("What about the second model’s battery?").run()
check("A follow-up can switch to the second model after selecting the first",
      a.session_state.frame.products == ("B08DBDSVBC",) and a.session_state.frame.issues == ("battery",))
a.chat_input[0].set_value("Show me alternatives.").run()
check("Assistant recommendation intent",a.session_state.frame.intent=="alternatives" and not a.exception)
a.chat_input[0].set_value("Show battery reviews for both models.").run()
check("Returning to reviews restores both compared models and their review evidence",
      a.session_state.frame.products == ("B09KQC7Z4S", "B08DBDSVBC")
      and a.session_state.frame.intent == "evidence" and len(a.session_state.review_turns[-1][2]) == 2)
a.chat_input[0].set_value("Compare the specs for both models.").run()
check("Assistant gives actual listing descriptions and ratings", a.session_state.frame.intent == "details"
      and len([block for block in a.expander if block.label.startswith("Listing details for")]) == 2)
a.chat_input[0].set_value("What is the current price?").run()
check("Assistant sends users to listings for live price", a.session_state.frame.intent == "availability"
      and any("no live prices" in x.value for x in a.markdown))
a.chat_input[0].set_value("What is the dataset?").run()
check("Assistant explains the dataset", a.session_state.frame.intent == "catalog"
      and any("9,626 buyer reviews" in x.value for x in a.markdown))
a.chat_input[0].set_value("Is it suitable for watching movies?").run()
check("Assistant searches the new use case rather than carrying over a prior topic",
      not a.session_state.frame.issues and a.session_state.frame.intent == "evidence" and not a.exception)
a.button(key="reset_chat").click().run()
check("Assistant reset",not a.session_state.review_turns)
route("Compare")
check("Comparison selected issue survives navigation",a.selectbox(key="comparison_issue").value=="durability")
bad=AppTest.from_string("import app\nfrom pathlib import Path\napp.DATA_DIR = Path('missing_release_test')\napp.main()",default_timeout=30).run()
check("Missing CSV does not crash the interface",len(bad.error)==1 and not bad.exception)


route("Review sentiment")
next(button for button in a.button if button.label == "Analyze sentiment").click().run()
check("Empty sentiment input shows guidance", any("at least three words" in x.value for x in a.info))
a.text_area[0].set_value("These headphones sound fantastic and fit comfortably. I love them.")
next(button for button in a.button if button.label == "Analyze sentiment").click().run()
check("Sentiment form predicts positive review tone", not a.exception and a.metric[0].value == "Positive")
a.text_area[0].set_value("Terrible headphones. The battery dies quickly and the sound is awful.")
next(button for button in a.button if button.label == "Analyze sentiment").click().run()
check("Sentiment form predicts negative review tone", not a.exception and a.metric[0].value == "Negative")
