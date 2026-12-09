"""Small tests of the scientific boundaries, rather than expected headline scores."""
import unittest
from unittest.mock import patch
import numpy as np
import lab
import create_lab as create


class ResearchIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(51)
        cls.raw = rng.normal(size=(3, 1000))
        cls.data = create.load_subject(1)
        cls.session = create.prepare_session(cls.data, "1train")

    def test_causal_filter_ignores_future_samples(self):
        changed = self.raw.copy()
        changed[:, 600:] += 1000
        np.testing.assert_array_equal(create.causal_filter(self.raw, 250)[:, :600],
                                      create.causal_filter(changed, 250)[:, :600])

    def test_alignment_whitens_reference(self):
        X = self.data["X"][:40]
        Y = lab.apply_alignment(X, lab.alignment_matrix(X))
        np.testing.assert_allclose(lab.mean_covariance(Y), np.eye(3), atol=1e-8)

    def test_chronological_and_disjoint_splits(self):
        session = self.session
        source, prefix, test = [session[k] for k in ["source_indices", "prefix_indices", "test_indices"]]
        self.assertEqual(len(prefix), 40)
        self.assertLess(max(source), min(prefix))
        self.assertLess(max(prefix), min(test))
        self.assertFalse(set(source) & set(test))
        self.assertFalse(set(prefix) & set(test))

    def test_future_trials_cannot_change_earlier_decisions(self):
        changed = dict(self.session)
        changed["test_X"] = self.session["test_X"].copy()
        changed["test_F"] = self.session["test_F"].copy()
        changed["test_y"] = self.session["test_y"].copy()
        changed["test_X"][30:] *= 25
        changed["test_F"][30:] += 10
        changed["test_y"][30:] = 1 - changed["test_y"][30:]
        _, original = create.simulate(self.session, "Drift + confidence")
        _, mutated = create.simulate(changed, "Drift + confidence")
        for column in ["predicted_class", "right_hand_probability", "covariance_shift", "query", "labels_before"]:
            np.testing.assert_array_equal(original[column][:30], mutated[column][:30])

    def test_unrequested_labels_never_change_model(self):
        changed = dict(self.session)
        changed["test_y"] = 1 - self.session["test_y"]
        _, original = create.simulate(self.session, "No queries")
        _, mutated = create.simulate(changed, "No queries")
        np.testing.assert_array_equal(original.right_hand_probability, mutated.right_hand_probability)

    def test_current_label_revealed_only_after_prediction(self):
        # Force an immediate query, then flip that exact trial's hidden label.
        changed = dict(self.session)
        changed["test_y"] = self.session["test_y"].copy()
        changed["test_y"][0] = 1 - changed["test_y"][0]
        _, original = create.simulate(self.session, "Confidence", confidence=1.01)
        _, mutated = create.simulate(changed, "Confidence", confidence=1.01)
        self.assertTrue(original.iloc[0]["query"])
        self.assertEqual(original.iloc[0].right_hand_probability, mutated.iloc[0].right_hand_probability)

    def test_budgets_all_trials_and_seed_reproducibility(self):
        for policy in create.POLICIES:
            score, table = create.simulate(self.session, policy)
            self.assertEqual(len(table), len(self.session["test_y"]))
            self.assertLessEqual(score["labels_requested"], 16)
            self.assertTrue((table[table["query"]].groupby("block").size() <= 1).all())
            expected_before = table["query"].cumsum().shift(1, fill_value=0)
            np.testing.assert_array_equal(table.labels_before, expected_before)
            if policy in ["Periodic", "Random"]:
                self.assertEqual(score["labels_requested"], 16)
        _, a = create.simulate(self.session, "Random", seed=43)
        _, b = create.simulate(self.session, "Random", seed=43)
        np.testing.assert_array_equal(a["query"], b["query"])
        np.testing.assert_array_equal(a.right_hand_probability, b.right_hand_probability)

    def test_no_target_test_in_reference_or_source_features(self):
        changed = {k: v.copy() for k, v in self.data.items()}
        changed["X"][self.session["test_indices"]] *= 50
        changed["y"][self.session["test_indices"]] = 1 - changed["y"][self.session["test_indices"]]
        mutated = create.prepare_session(changed, "1train")
        np.testing.assert_array_equal(self.session["source_F"], mutated["source_F"])
        np.testing.assert_array_equal(self.session["prefix_X"], mutated["prefix_X"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
