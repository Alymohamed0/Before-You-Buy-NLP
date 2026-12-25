"""Regression checks for selected-model conversation context (no API calls)."""
import json
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from resources import engine


def main():
    calls = []

    def fake_gemini(instructions, text, **kwargs):
        calls.append(json.loads(text))
        return "The listing describes these features [1]."

    with patch.object(engine, "gemini_answer", side_effect=fake_gemini):
        app = AppTest.from_file("app.py", default_timeout=120).run()
        app.get("button_group")[0].set_value("Ask the assistant").run()
        app.multiselect(key="chat_choices").set_value(["B09KQC7Z4S", "B08DBDSVBC"]).run()
        app.chat_input[0].set_value("hello who are you").run()
        app.chat_input[0].set_value("i want you to tell me about the models i sent").run()
        assert not app.exception
        assert app.session_state.frame.intent == "details"
        assert app.session_state.frame.products == ("B09KQC7Z4S", "B08DBDSVBC")
        assert calls[-1]["selected_models_in_order"] == ["Bose QuietComfort 35 II", "Sony WH-1000XM4"]
        assert [s["model"] for s in calls[-1]["sources"]] == calls[-1]["selected_models_in_order"]
        assert len(calls[-1]["recent_turns"]) == 1
        app.chat_input[0].set_value("What about the second model's battery?").run()
        assert not app.exception
        assert app.session_state.frame.products == ("B08DBDSVBC",)
        assert calls[-1]["sources"][-1]["model"] == "Sony WH-1000XM4"
        app.multiselect(key="chat_choices").set_value(["B08DBDSVBC", "B08PFW1S1V"]).run()
        app.chat_input[0].set_value("Tell me about the selected models").run()
        assert not app.exception
        assert calls[-1]["selected_models_in_order"] == ["Sony WH-1000XM4", "Soundcore Life Q20"]
        app.chat_input[0].set_value("Which model should I buy?").run()
        assert not app.exception and app.session_state.frame.intent == "priority"
    with patch.object(engine, "gemini_answer", return_value=""):
        app.chat_input[0].set_value("Tell me about the models I selected").run()
        assert not app.exception
        assert any("Highlights from the product listing" in x.value for x in app.caption)
    print("PASS selected models, follow-ups, changed selection, priority and local fallback")


if __name__ == "__main__":
    main()
