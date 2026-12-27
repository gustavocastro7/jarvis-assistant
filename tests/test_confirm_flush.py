import threading
import unittest
from unittest import mock

from jarvis.assistant import Assistant


class ConfirmFlushTests(unittest.TestCase):
    def test_old_audio_is_dropped_before_listening_for_the_answer(self):
        ears = mock.Mock()
        ears.record_command.return_value = None
        assistant = Assistant.__new__(Assistant)
        assistant.ears = ears
        assistant._hear_yes_no({"answer": None}, threading.Event())
        names = [c[0] for c in ears.method_calls]
        self.assertEqual(names, ["flush", "record_command", "flush", "record_command"])


if __name__ == "__main__":
    unittest.main()
