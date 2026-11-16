import unittest

from evaluate_bubble_features import metrics


class MetricsTests(unittest.TestCase):
    def test_accuracy_can_hide_all_missed_errors(self):
        result = metrics([1, 1, 1, 0], [.9, .9, .9, .9])
        self.assertEqual(result['accuracy'], .75)
        self.assertEqual(result['balancedAccuracy'], .5)
        self.assertEqual(result['incorrectRecall'], 0)
        self.assertEqual(result['confusionMatrix'], [[0, 1], [0, 3]])
        self.assertEqual(result['rocAuc'], .5)

    def test_discrimination_and_probability_quality_are_distinct(self):
        good = metrics([0, 0, 1, 1], [.1, .2, .8, .9])
        overconfident = metrics([0, 0, 1, 1], [.8, .85, .9, .95])
        self.assertEqual(good['rocAuc'], overconfident['rocAuc'])
        self.assertEqual(good['incorrectRecall'], 1)
        self.assertEqual(overconfident['incorrectRecall'], 0)
        self.assertLess(good['bce'], overconfident['bce'])
        self.assertLess(good['brierScore'], overconfident['brierScore'])

    def test_single_class_and_invalid_probabilities(self):
        result = metrics([1, 1], [.8, .9])
        self.assertIsNone(result['rocAuc'])
        self.assertIsNone(result['incorrectRecall'])
        for labels, probabilities in [([], []), ([0], [float('nan')]), ([2], [.5]), ([1], [0])]:
            with self.assertRaises(ValueError):
                metrics(labels, probabilities)


if __name__ == '__main__':
    unittest.main()
