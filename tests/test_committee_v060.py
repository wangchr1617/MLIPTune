"""Relative committee acquisition and deterministic bootstrapped campaign lineage."""
from pathlib import Path
import unittest

from matris_workflow import acquisition
from matris_workflow.manifest import load
from matris_workflow.recipes import periodic
from mlip_tune import Run

import test_adaptive_campaign as fixtures


class RelativeCommitteeTests(unittest.TestCase):
    def policy(self, **ranking):
        config = {
            "model": {"device": "cpu"}, "training": {"ensemble_seeds": [3, 5]},
            "sampling": {"strategy": "iterative_md"}, "selection": ranking,
        }
        return acquisition.settings(config, "matris")

    def test_relative_configuration_has_no_implicit_absolute_floor(self):
        self.assertEqual(self.policy(top_fraction=.25)["min_force_std_eV_A"], 0.)
        self.assertEqual(self.policy(top_k=2, min_force_std_eV_A=.1)["min_force_std_eV_A"], .1)
        self.assertEqual(self.policy()["min_force_std_eV_A"], .05)
        for rank in ({"top_k": True}, {"top_k": 0}, {"top_fraction": 2}, {"top_fraction": 0},
                     {"top_fraction": .5, "top_k": 2}):
            with self.subTest(rank=rank), self.assertRaisesRegex(ValueError, "top_k|top_fraction"):
                self.policy(**rank)

    def test_rank_pool_skips_too_low_scores_and_deduplicates_before_quota(self):
        scores = {"a": .004, "copy": .005, "x": .004, "b": .004, "c": .003}
        identities = {"a": "shared", "copy": "shared", "x": "x", "b": "b", "c": "c"}
        self.assertEqual(acquisition.relative_pool(scores, identities, 2, top_fraction=.1),
                         {"a", "copy", "b"})
        self.assertEqual(acquisition.relative_pool(scores, identities, 2, top_k=1, min_score=.0045),
                         {"copy"})
        self.assertEqual(acquisition.relative_pool(scores, identities, 2, top_k=1, min_score=.01), set())

    def test_periodic_top_rank_preserves_fps_and_excludes_heldout(self):
        structures = {key: fixtures.silicon(offset) for key, offset in
                      (("a", .01), ("b", .04), ("c", .08), ("held", .16))}
        rows = [{"id": key, "branch": "b", "network": "train", "recipe": "Si",
                 "window": i, "converged": True} for i, key in enumerate(structures)]
        values = {"a": .001, "b": .002, "c": .003, "held": 99.}
        result = periodic.select(rows, structures, [structures["held"]], 2,
                                 score=lambda atoms, row: values[row["id"]],
                                 relative={"top_k": 2})
        self.assertEqual({row["id"] for row in result["frames"]}, {"b", "c"})
        self.assertNotIn("held", result["committee_scores_eV_A"])
        point = {row["id"]: row for row in result["projection"]["b"]["points"]}
        self.assertEqual(point["a"]["status"], "below_rank")

    def test_ranked_phonon_candidate_keeps_both_displacement_signs(self):
        offsets = {"seed": 0., "a-": -.01, "a+": .01, "b-": -.04, "b+": .04}
        structures = {key: fixtures.silicon(offset) for key, offset in offsets.items()}
        rows = [{"id": key, "branch": "b", "network": "train", "recipe": "Si",
                 "window": i, "converged": True} for i, key in enumerate(structures)]
        rows[0]["is_reference"] = True
        for row in rows[1:]:
            key = row["id"]
            row.update(mode_index=int(key.startswith("b")), sign=1 if key.endswith("+") else -1)
        values = {"a-": .001, "a+": .004, "b-": .002, "b+": .003}
        result = periodic.select(rows, structures, [], 3, score=lambda atoms, row: values[row["id"]],
                                 relative={"top_k": 1})
        self.assertEqual({row["id"] for row in result["frames"]}, {"seed", "a-", "a+"})


class BootstrapCommitteeTests(unittest.TestCase):
    def test_bootstrap_reuses_seed_and_changes_member_multiset(self):
        keys = ["e", "a", "d", "b", "c"]
        a = acquisition.bootstrap_sample(keys, 3, seed=3)
        b = acquisition.bootstrap_sample(keys[::-1], 3, seed=3)
        c = acquisition.bootstrap_sample(keys, 3, seed=5)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        frames, pairs, report = a
        self.assertEqual(set(frames) - set(keys), set())
        self.assertEqual(len(frames), len(keys))
        self.assertEqual(len(pairs), 3)
        self.assertEqual(sum(report["frame_counts"].values()), len(keys))
        self.assertEqual(sum(report["pair_counts"].values()), 3)
        self.assertLess(len(report["frame_counts"]), len(keys))

    def test_bootstrap_config_validates_boolean_and_requires_members(self):
        for setting in ({"ensemble_bootstrap": "yes"}, {"ensemble_bootstrap": True}):
            with self.subTest(setting=setting), self.assertRaisesRegex(ValueError, "ensemble_bootstrap"):
                acquisition.ensemble_seeds({"training": setting}, "matris")

    def test_round_retains_bootstrap_lineage_without_reading_holdout_label(self):
        fixture = fixtures.AdaptiveCampaignTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.outcomes = [.14, .15, .16, .17]
        fixture.config.write_text(fixture.config.read_text().replace("label_budget = 1", "label_budget = 2") + """
[training]
ensemble_seeds = [3, 5]
ensemble_bootstrap = true

[selection]
top_fraction = 0.1
""")
        run = Run.initialize(fixture.config, fixture.root / "run")
        (fixture.root / "held.json").unlink()
        run.advance(execute=True)
        moved = run.advance(execute=True, results=fixture.enter(run))
        self.assertEqual(moved["round"], 2)
        parent = run._report("train")["ensemble"]["members"]
        for member in parent:
            report = member["bootstrap"]
            self.assertEqual(sum(report["frame_counts"].values()), 2)
            self.assertNotIn("held", report["frame_counts"])
        active = Path(moved["active_run"])
        self.assertEqual(
            [row["bootstrap_sha256"] for row in Run(active).config["iteration_parent"]["committee"]],
            [member["bootstrap_sha256"] for member in parent],
        )
        second_results = fixture.enter(Run(run.root), active)
        picked = load(active / "select" / "report.json")
        self.assertEqual(picked["committee"]["top_fraction"], .1)
        self.assertEqual(
            [row["bootstrap_sha256"] for row in picked["committee"]["members"]],
            [member["bootstrap_sha256"] for member in parent],
        )
        run.advance(execute=True, results=second_results)
        second = Run(active)._report("train")["ensemble"]["members"]
        for prior, member in zip(parent, second, strict=True):
            self.assertNotEqual(prior["bootstrap_sha256"], member["bootstrap_sha256"])
            self.assertEqual(sum(member["bootstrap"]["frame_counts"].values()), 4)
            self.assertNotIn("held", member["bootstrap"]["frame_counts"])
