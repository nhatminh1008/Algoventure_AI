import io
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
import zipfile

import torch

from audit_csedm import ARCHIVE_SHA, source_model
from bubble_feature_simplekt import FeatureSimpleKT
from bubble_state_features import ALL_FEATURE_NAMES
from train_bubble_features import evaluate_bce, read_records, sha256, validate_feature_contract


class FeatureModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configured = os.environ.get("BUBBLE_SIMPLEKT_ARCHIVE")
        if not configured:
            raise unittest.SkipTest("Set BUBBLE_SIMPLEKT_ARCHIVE to the frozen research archive")
        archive = Path(configured)
        if sha256(archive) != ARCHIVE_SHA:
            raise AssertionError("Test archive checksum differs from pinned source")
        cls.temp = tempfile.TemporaryDirectory()
        with zipfile.ZipFile(archive) as source:
            cls.base_class = source_model(source, Path(cls.temp.name))
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        torch.manual_seed(17)
        self.features = torch.randn(1, 7, 5)
        self.responses = torch.tensor([[1, 0, 1, 1, 0, 1, 0]], dtype=torch.int64)

    def model(self, nonconstant=False):
        result = FeatureSimpleKT(self.base_class, 5, .8, linear_residual=True).eval()
        if nonconstant:
            # Ensure causality tests cannot pass merely because the output is
            # the constant epoch-zero prior.
            torch.nn.init.normal_(result.core.out[-1].weight, std=.2)
            torch.nn.init.normal_(result.feature_residual.weight, std=.1)
        return result

    def test_initial_output_is_train_prior_for_novel_boards(self):
        model = self.model()
        with torch.inference_mode():
            for features in (self.features, self.features * 3 + 7):
                actual = model(features, self.responses)
                torch.testing.assert_close(actual, torch.full((1, 7), .8), atol=1e-7, rtol=0)
        self.assertEqual(model.core.n_pid, 0)

    def test_current_and_future_labels_and_future_boards_cannot_change_prefix(self):
        model = self.model(nonconstant=True)
        with torch.inference_mode():
            original = model(self.features, self.responses)
            for current in (0, 3, 6):
                changed_labels = self.responses.clone()
                changed_labels[:, current:] = 1 - changed_labels[:, current:]
                changed_features = self.features.clone()
                changed_features[:, current + 1:] += 50
                actual = model(changed_features, changed_labels)
                torch.testing.assert_close(actual[:, :current + 1], original[:, :current + 1], atol=1e-7, rtol=0)

    def test_prefix_is_identical_when_future_steps_are_absent(self):
        model = self.model(nonconstant=True)
        with torch.inference_mode():
            full = model(self.features, self.responses)
            for length in (1, 3, 6):
                prefix = model(self.features[:, :length], self.responses[:, :length])
                torch.testing.assert_close(prefix, full[:, :length], atol=1e-7, rtol=0)

    def test_model_can_use_current_board_and_earlier_response(self):
        model = self.model(nonconstant=True)
        with torch.inference_mode():
            original = model(self.features, self.responses)
            changed_features = self.features.clone()
            changed_features[:, 3] += 5
            board_effect = model(changed_features, self.responses)
            self.assertGreater(float((board_effect[:, 3] - original[:, 3]).abs().max()), 1e-6)
            changed_labels = self.responses.clone()
            changed_labels[:, 0] = 1 - changed_labels[:, 0]
            history_effect = model(self.features, changed_labels)
            self.assertGreater(float((history_effect[:, 1:] - original[:, 1:]).abs().max()), 1e-6)

    def test_strict_serialization_reload_preserves_predictions(self):
        model = self.model(nonconstant=True)
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)
        restored = self.model()
        restored.load_state_dict(torch.load(buffer, weights_only=True), strict=True)
        with torch.inference_mode():
            self.assertTrue(torch.equal(model(self.features, self.responses), restored(self.features, self.responses)))

    def test_legacy_config_without_residual_remains_strict_loadable(self):
        legacy = FeatureSimpleKT(self.base_class, 5, .8, linear_residual=False)
        restored = FeatureSimpleKT(self.base_class, 5, .8)
        restored.load_state_dict(legacy.state_dict(), strict=True)
        self.assertIsNone(restored.feature_residual)

    def test_direct_path_learns_shared_feature_signal_from_training_labels(self):
        model = self.model()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.feature_residual.weight.requires_grad_(True)
        features = torch.zeros(1, 5, 5)
        features[0, :, 0] = torch.tensor([0., 1., -1., 1., -1.])
        responses = torch.tensor([[1, 1, 0, 1, 0]], dtype=torch.int64)
        optimizer = torch.optim.SGD(model.feature_residual.parameters(), lr=1.)
        loss_fn = torch.nn.functional.binary_cross_entropy_with_logits
        before = float(loss_fn(model.logits(features, responses)[:, 1:], responses[:, 1:].float()).detach())
        for _ in range(10):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model.logits(features, responses)[:, 1:], responses[:, 1:].float())
            loss.backward()
            optimizer.step()
        with torch.inference_mode():
            after = float(loss_fn(model.logits(features, responses)[:, 1:], responses[:, 1:].float()))
            probabilities = model(features, responses)
        self.assertLess(after, before * .4)
        self.assertGreater(float(probabilities[0, 1]), float(probabilities[0, 2]))

    def test_invalid_shapes_nonfinite_features_and_labels_rejected(self):
        model = self.model()
        for features, labels in (
            (self.features[..., :4], self.responses),
            (self.features, self.responses[:, :3]),
            (self.features * float("nan"), self.responses),
            (self.features, self.responses.float()),
            (self.features, self.responses + 2),
        ):
            with self.assertRaises(ValueError):
                model(features, labels)


class DatasetInputTests(unittest.TestCase):
    def test_stale_files_feature_order_and_feature_code_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for name in ("train.jsonl", "validation.jsonl"):
                (folder / name).write_text("fixed test contents\n", encoding="utf-8")
            metadata = dict(encodingVersion="bubble-state-features-v1", featureNames=list(ALL_FEATURE_NAMES),
                filesSha256={name:sha256(folder / name) for name in ("train.jsonl", "validation.jsonl")},
                sourceCodeSha256={"bubble_state_features.py":sha256(Path(__file__).with_name("bubble_state_features.py"))})
            validate_feature_contract(metadata, folder)
            for patch in ({"encodingVersion":"other"}, {"featureNames":list(reversed(ALL_FEATURE_NAMES))},
                          {"sourceCodeSha256":{"bubble_state_features.py":"stale"}}):
                with self.assertRaises(ValueError):
                    validate_feature_contract({**metadata, **patch}, folder)
            (folder / "train.jsonl").write_text("changed contents\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_feature_contract(metadata, folder)

    def test_invalid_and_duplicate_learner_sequences_rejected(self):
        valid = dict(learnerId="pseudonym", features=[[.1, .2], [.2, .3]], responses=[1, 0])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "input.jsonl"
            path.write_text(json.dumps(valid) + "\n", encoding="utf-8")
            self.assertEqual(read_records(path, 2, 200), [valid])
            cases = [[valid, valid], [{**valid, "responses": [1, True]}],
                     [{**valid, "features": [[.1], [.2]]}],
                     [{**valid, "features": [[.1, float("inf")], [.2, .3]]}], []]
            for records in cases:
                path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_records(path, 2, 200)

    def test_eval_weights_targets_and_excludes_first_response(self):
        class FixedLogits:
            def eval(self):
                return self

            def logits(self, features, responses):
                return features[:, :, 0]

        logit = math.log(.8 / .2)
        feeds = [
            (torch.tensor([[[100.], [logit]]]), torch.tensor([[0, 1]])),
            (torch.tensor([[[-100.], [logit], [logit], [logit]]]), torch.tensor([[1, 0, 0, 1]])),
        ]
        expected = -(2 * math.log(.8) + 2 * math.log(.2)) / 4
        self.assertAlmostEqual(evaluate_bce(FixedLogits(), feeds), expected, places=6)


if __name__ == "__main__":
    unittest.main()
