import unittest

from log_parser.log_cleaner import LogCleaner


class LogCleanerTests(unittest.TestCase):
    def test_clean_returns_normalized_message(self):
        cleaner = LogCleaner()

        self.assertEqual(cleaner.clean("  Found   0 Backups  "), "found 0 backups")


if __name__ == "__main__":
    unittest.main()
