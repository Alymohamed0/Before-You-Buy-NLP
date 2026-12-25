"""Regression test for review-grounded conversational follow-ups."""
import json
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from resources import engine


def main():
    calls = []

    def fake_gemini(instructions, text, **kwargs):
        calls.append((instructions, json.loads(text)))
        return "The buyer described their experience with calls [1]."

    records = [("Model A", "Calls", "Calls sound clear."), ("Model B", "Calls", "Calls sound muffled.")]
    with patch.object(engine, "gemini_answer", side_effect=["Both models sound clear [1].",
                                                           "Model A sounds clear [1]; Model B sounds muffled [2]."]) as mock:
        assert "Model B" in engine.summarize_reviews(records, source_kind="opinion", question="Are they good?")
        assert mock.call_count == 2

    with patch.object(engine, "gemini_answer", side_effect=fake_gemini):
        app = AppTest.from_file("app.py", default_timeout=120).run()
        app.get("button_group")[0].set_value("Ask the assistant").run()
        assert any("Hi, I’m Audio Scout" in item.value for item in app.markdown)
        app.multiselect(key="chat_choices").set_value(["B09KQC7Z4S", "B08DBDSVBC"]).run()
        app.chat_input[0].set_value("How are the calls?").run()
        assert not app.exception
        first = [x for x in calls[-1][1]["sources"] if x["topic"] != "Catalog listing"]
        assert first and all(x["topic"] == "Microphone & calls" for x in first)
        app.chat_input[0].set_value("What do you think?").run()
        assert not app.exception
        assert app.session_state.frame.intent == "opinion"
        follow = calls[-1][1]["sources"]
        assert [(x["model"], x["topic"], x["excerpt"]) for x in follow] == [
            (x["model"], x["topic"], x["excerpt"]) for x in first
        ]
        assert "opinion" in calls[-1][0].lower() or "judgment" in calls[-1][0].lower()
        for wording in ("so does it good ?", "is it good?", "are they any good?", "so is it worth buying?"):
            app.chat_input[0].set_value(wording).run()
            assert not app.exception and app.session_state.frame.intent == "opinion"
            assert [(x["model"], x["topic"], x["excerpt"]) for x in calls[-1][1]["sources"]] == [
                (x["model"], x["topic"], x["excerpt"]) for x in first
            ]
        app.chat_input[0].set_value("Does it support multipoint?").run()
        assert not app.exception and app.session_state.frame.intent == "context"
        assert any(x["topic"] == "Catalog listing" for x in calls[-1][1]["sources"])
        app.chat_input[0].set_value("How do I use this app?").run()
        assert not app.exception and calls[-1][1]["question"] == "How do I use this app?"
        assert calls[-1][1]["selected_models"] == ["Bose QuietComfort 35 II", "Sony WH-1000XM4"]
        assert "Before You Buy" in calls[-1][0]
        app.chat_input[0].set_value("What about the second model's battery?").run()
        assert not app.exception
        assert app.session_state.frame.products == ("B08DBDSVBC",)
        app.chat_input[0].set_value("What do you think?").run()
        assert not app.exception
        assert all(x["model"] == "Sony WH-1000XM4" and x["topic"] == "Battery & charging"
                   for x in calls[-1][1]["sources"])
        app.multiselect(key="chat_choices").set_value(["B08PFW1S1V"]).run()
        app.chat_input[0].set_value("What do you think?").run()
        assert not app.exception
        assert all(x["model"] == "Soundcore Life Q20" for x in calls[-1][1]["sources"])
        app.chat_input[0].set_value("ايه رأيك؟").run()
        assert not app.exception and app.session_state.frame.intent == "opinion"
    print("PASS grounded opinions, topic and model changes, Arabic follow-up")


if __name__ == "__main__":
    main()