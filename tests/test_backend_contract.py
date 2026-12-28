from pathlib import Path
import unittest
from unittest.mock import patch

from matris_workflow import training
from matris_workflow.backends import get_backend


class BackendContractTests(unittest.TestCase):
    def test_adapters_share_optional_runtime_entry_points(self):
        for name in ("matris", "mace", "sevennet"):
            runtime = get_backend(name).load()
            self.assertTrue(runtime.__name__.endswith(f".backends.{name}"))
            self.assertTrue(callable(runtime.calculator))
            self.assertTrue(callable(runtime.fit))

    def test_calculator_uses_adapter_contract_and_legacy_calls_keep_device(self):
        key = Path("trusted.pth.tar")
        settings = {"device": "cpu"}
        with patch("matris_workflow.backends.matris.calculator", return_value=object()) as factory:
            self.assertIs(training.build_calculator("matris", key, settings), factory.return_value)
            factory.assert_called_once_with(key, settings)
        with patch("matris_workflow.backends.matris.calculator", return_value=object()) as factory:
            self.assertIs(training.calculator(key, "cpu"), factory.return_value)
            factory.assert_called_once_with(key, settings)
