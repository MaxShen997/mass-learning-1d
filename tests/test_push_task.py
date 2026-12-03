import unittest

from pusher_learning.task import advance_task, eligible_indices, margins


class PushTask(unittest.TestCase):
    def test_one_transition(self):
        for values in [(0.01, 0, 0), (0.01, 0, 0.001), (-0.001, 1, 0), (-0.001, 0, 0.001)]:
            self.assertIsNone(advance_task(None, 0, margins(*values)))
        self.assertEqual(eligible_indices(6, True), [6, 7])
        first = advance_task(None, 6, margins(-0.0001, 1, 0.0001))
        self.assertEqual(first, 6)
        self.assertEqual(eligible_indices(7, first is None), [None])
