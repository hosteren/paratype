"""A gate is only worth something if it has been seen to say no."""

import unittest

from gate import judge


def score(da, en, loops=0, failed=0, clips=200):
    return {
        "clips": clips,
        "loops": loops,
        "failed": failed,
        "wer": {
            "all": {"errors": da + en, "words": 2000},
            "da": {"errors": da, "words": 1000},
            "en": {"errors": en, "words": 1000},
        },
    }


ENGLISH_PARENT = score(da=200, en=80)
DANISH_PARENT = score(da=60, en=200)


class Gate(unittest.TestCase):
    def judge(self, candidate):
        return judge(candidate, [ENGLISH_PARENT, DANISH_PARENT], ["da", "en"])

    def test_passes_a_better_model(self):
        self.assertEqual(self.judge(score(da=65, en=85)), [])

    def test_refuses_no_overall_gain(self):
        self.assertTrue(self.judge(score(da=190, en=80)))

    def test_refuses_trading_one_language_for_the_other(self):
        # Better on average than either parent, but English is wrecked.
        reasons = self.judge(score(da=30, en=150))
        self.assertEqual(len(reasons), 1)
        self.assertIn("en error", reasons[0])

    def test_refuses_loops_and_failures(self):
        self.assertTrue(self.judge(score(da=65, en=85, loops=1)))
        self.assertTrue(self.judge(score(da=65, en=85, failed=1)))

    def test_refuses_a_different_test_set(self):
        self.assertTrue(self.judge(score(da=1, en=1, clips=10)))


if __name__ == "__main__":
    unittest.main()
