"""The online brain (FreeLLMAPI): translation, fallback to Ollama, and what never leaves the PC.
Nothing goes on the network."""

import json
import unittest
from unittest import mock

from jarvis import openai_provider
from jarvis.brain import Brain, BrainUnavailable
from tests.helpers import make_config


def cloud_reply(content="", calls=None):
    return {"choices": [{"message": {"role": "assistant", "content": content, "tool_calls": calls}}]}


class Translation(unittest.TestCase):
    def test_tool_calls_get_ids_and_answers(self):
        history = [{"role": "user", "content": "hi"},
                   {"role": "assistant", "content": "", "tool_calls": [
                       {"function": {"name": "volume", "arguments": {"level": 30}}},
                       {"function": {"name": "media", "arguments": {}}}]},
                   {"role": "tool", "content": "Done.", "tool_name": "volume"},
                   {"role": "user", "content": "again"}]
        out = openai_provider.to_openai(history)
        calls = out[1]["tool_calls"]
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"level": 30})
        self.assertEqual([m["tool_call_id"] for m in out if m["role"] == "tool"], [c["id"] for c in calls])
        self.assertEqual(out[-1], {"role": "user", "content": "again"})

    def test_reply_arguments_become_a_dict(self):
        call = {"id": "x", "function": {"name": "volume", "arguments": '{"level": 30}'}}
        message = openai_provider.from_openai(cloud_reply(None, [call]))["message"]
        self.assertEqual(message["tool_calls"], [{"function": {"name": "volume", "arguments": {"level": 30}}}])

    def test_an_empty_reply_is_an_error(self):
        with self.assertRaises(openai_provider.ProviderError):
            openai_provider.from_openai(cloud_reply(""))


class Online(unittest.TestCase):
    def brain(self):
        toolbox = mock.MagicMock()
        toolbox.schemas.return_value = []
        toolbox.memory = None
        brain = Brain(make_config(llm_provider="openai"), toolbox, log=lambda *a: None)
        brain._request = mock.MagicMock(return_value={"message": {"role": "assistant", "content": "local"}})
        return brain

    def test_answers_from_the_cloud_without_touching_ollama(self):
        brain = self.brain()
        with mock.patch.object(brain.remote, "chat", return_value={"message": {"content": "cloud"}}):
            self.assertEqual(brain.ask("hello"), "cloud")
        brain._request.assert_not_called()

    def test_falls_back_to_ollama(self):
        brain = self.brain()
        with mock.patch.object(brain.remote, "chat", side_effect=openai_provider.ProviderError("down")):
            self.assertEqual(brain.ask("hello"), "local")

    def test_pictures_stay_on_this_pc(self):
        brain = self.brain()
        with mock.patch.object(brain.remote, "chat") as chat:
            brain._chat([{"role": "user", "content": "what is this", "images": ["abc"]}])
        chat.assert_not_called()

    def test_needs_a_key_but_not_ollama(self):
        brain = self.brain()
        with mock.patch("jarvis.openai_provider.api_key", return_value=""):
            with self.assertRaises(BrainUnavailable):
                brain.check()
        with mock.patch("jarvis.openai_provider.api_key", return_value="k"):
            brain.check()
        brain._request.assert_not_called()

    def test_ollama_is_still_the_default(self):
        self.assertIsNone(Brain(make_config(), mock.MagicMock()).remote)


if __name__ == "__main__":
    unittest.main()
