import unittest

from test_sampling_strategies import dimer, HarmonicDimer
from test_sampling_v040 import ThresholdCalculator


class MDCore(unittest.TestCase):
    def test_active_sampling_uses_same_kernel_and_unrounded_observations(self):
        from matris_workflow import md_core, samplers
        self.assertIs(md_core.md_windows, samplers.md_windows)
        args = dict(steps=8, ensemble="nvt", sample_every=3)
        samples, trace = samplers.md_windows(dimer(), HarmonicDimer(), args, velocity_seed=13)
        states = []
        frames, stream = md_core.md_windows(dimer(), HarmonicDimer(), args, velocity_seed=13,
                                            observe=lambda a, state, p: states.append(state), retain=False)
        self.assertEqual(frames, [])
        self.assertEqual(trace["end"], stream["end"])
        self.assertEqual([s["step"] for s in states], list(range(9)))
        self.assertEqual([a.positions.tolist() for a, _ in samples],
                         [states[i]["positions_A"] for i in (3, 6, 8)])

    def test_energy_limit_survives_a_restart(self):
        from matris_workflow.md_core import md_windows
        settings = dict(steps=2, ensemble="nve", max_energy_change_eV_per_atom=1.)
        _, trace = md_windows(dimer(), ThresholdCalculator(), settings, velocity_seed=29)
        _, resumed = md_windows(dimer(), ThresholdCalculator(), settings, initial=trace["end"],
                                reference_energy_per_atom=3.)
        self.assertEqual(resumed["termination"]["reason"], "energy_change_limit")
