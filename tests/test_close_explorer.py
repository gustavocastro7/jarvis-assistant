import unittest
from unittest import mock

from jarvis import tools

from .helpers import make_config


class CloseExplorerTests(unittest.TestCase):
    def setUp(self):
        self.toolbox = tools.Toolbox.__new__(tools.Toolbox)
        self.toolbox.cfg = make_config()

    def test_closes_folder_windows_by_any_of_their_names(self):
        for name in ("File Explorer", "explorer", "Windows Explorer"):
            with mock.patch.object(tools, "_powershell", return_value="File Explorer\n") as run:
                self.assertEqual(self.toolbox.close_app(name), "Closed File Explorer.")
                run.assert_called_once_with(tools.CLOSE_EXPLORER)

    def test_says_when_no_folder_window_is_open(self):
        with mock.patch.object(tools, "_powershell", return_value=""):
            self.assertIn("no File Explorer window", self.toolbox.close_app("explorer"))


if __name__ == "__main__":
    unittest.main()
