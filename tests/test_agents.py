"""Helper agent: Claude Code, always asking first. Nothing real runs: the programs are never started."""

import subprocess
import unittest
from unittest import mock

from jarvis import agents
from jarvis.tools import Toolbox
from tests.helpers import make_config
from tests.test_assistant import RecordingHost


class Running(unittest.TestCase):
    def done(self, code, out):
        return subprocess.CompletedProcess([], code, stdout=out, stderr="")

    @mock.patch("jarvis.agents.find_program", return_value="claude.cmd")
    @mock.patch("jarvis.agents.subprocess.run")
    def test_claude_one_shot(self, run, _):
        run.return_value = self.done(0, "Claude's answer")
        self.assertEqual(agents.ask_claude("x"), (True, "Claude's answer"))
        self.assertEqual(run.call_args.args[0][:3], ["claude.cmd", "-p", "x"])

    @mock.patch("jarvis.agents.find_program", return_value="claude.cmd")
    @mock.patch("jarvis.agents.subprocess.run")
    def test_claude_failing_or_empty(self, run, _):
        run.return_value = self.done(2, "Partial work")
        self.assertFalse(agents.ask_claude("x")[0])
        run.return_value = self.done(0, "")
        self.assertFalse(agents.ask_claude("x")[0])
        run.side_effect = subprocess.TimeoutExpired("claude", 1)
        self.assertEqual(agents.ask_claude("x", minutes=1)[0], False)

    @mock.patch("jarvis.agents.find_program", return_value=None)
    def test_not_installed(self, _):
        self.assertEqual(agents.ask_claude("x"), (False, "Claude Code isn't installed."))


@mock.patch("jarvis.agents.find_program", side_effect=lambda name: f"{name}.exe")
class HandOff(unittest.TestCase):
    def toolbox(self, answer=True, **settings):
        host = RecordingHost(answer)
        return Toolbox(make_config(**settings), host), host

    def test_claude_does_it_after_a_yes(self, _):
        toolbox, host = self.toolbox()
        with mock.patch("jarvis.agents.ask_claude", return_value=(True, "Claude did it")) as claude:
            self.assertIn("Claude did it", toolbox.run("hand_off", {"task": "plan a trip"}))
        claude.assert_called_once()
        self.assertEqual(len(host.questions), 1)
        self.assertIn("Anthropic", host.questions[0])  # says the job leaves the PC

    def test_saying_no_runs_nothing(self, _):
        toolbox, host = self.toolbox(answer=False)
        with mock.patch("jarvis.agents.ask_claude") as claude:
            self.assertIn("said no", toolbox.run("hand_off", {"task": "plan a trip"}))
        claude.assert_not_called()

    def test_reports_when_claude_fails(self, _):
        toolbox, host = self.toolbox()
        with mock.patch("jarvis.agents.ask_claude", return_value=(False, "Claude was still working")):
            self.assertTrue(toolbox.run("hand_off", {"task": "x"}).startswith("Error"))

    def test_turned_off(self, _):
        toolbox, host = self.toolbox(helper_agent=False)
        self.assertTrue(toolbox.run("hand_off", {"task": "x"}).startswith("Error"))
        self.assertEqual(host.questions, [])


if __name__ == "__main__":
    unittest.main()
