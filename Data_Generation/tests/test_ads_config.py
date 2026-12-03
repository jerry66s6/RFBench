from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest.mock import patch

from nl_rf_agent.ads_interface.ads_config import ADSInstall


class ADSInstallEnvironmentTests(unittest.TestCase):
    def test_environment_sets_headless_ads_launcher_vars(self) -> None:
        root = Path(r"C:\Program Files\Keysight\ADS2025_Update1")
        install = ADSInstall(
            root=root,
            ads_exe=root / "bin" / "ads.exe",
            momentum_wrapper=root / "bin" / "adsMomWrapper.bat",
            python_exe=root / "tools" / "python" / "python.exe",
        )
        env = install.environment()

        self.assertEqual(env["HPEESOF_DIR"], str(root))
        self.assertEqual(env["COMPL_DIR"], str(root))
        self.assertEqual(env["DEINVOKE_NO_SPLASH"], "1")
        self.assertEqual(env["ADS_NO_BACKGROUND"], "on")
        self.assertIn(str(root / "bin"), env["PATH"])

    @unittest.skipUnless(os.name == "nt", "ADS PATH semantics are Windows-specific")
    def test_environment_deduplicates_ads_path_entries(self) -> None:
        root = Path(r"C:\Program Files\Keysight\ADS2025_Update1")
        install = ADSInstall(
            root=root,
            ads_exe=root / "bin" / "ads.exe",
            momentum_wrapper=root / "bin" / "adsMomWrapper.bat",
            python_exe=root / "tools" / "python" / "python.exe",
        )
        ads_bin = str(root / "bin")
        with patch.dict(os.environ, {"PATH": os.pathsep.join([ads_bin, ads_bin, r"C:\Windows\System32"])}, clear=False):
            env = install.environment()

        entries = env["PATH"].split(os.pathsep)
        self.assertEqual(entries.count(ads_bin), 1)

    @unittest.skipUnless(os.name == "nt", "ADS PATH semantics are Windows-specific")
    def test_apply_to_current_process_is_idempotent(self) -> None:
        root = Path(r"C:\Program Files\Keysight\ADS2025_Update1")
        install = ADSInstall(
            root=root,
            ads_exe=root / "bin" / "ads.exe",
            momentum_wrapper=root / "bin" / "adsMomWrapper.bat",
            python_exe=root / "tools" / "python" / "python.exe",
        )
        ads_bin = str(root / "bin")
        with patch.dict(os.environ, {"PATH": r"C:\Windows\System32"}, clear=False):
            install.apply_to_current_process()
            install.apply_to_current_process()
            entries = os.environ["PATH"].split(os.pathsep)

        self.assertEqual(entries.count(ads_bin), 1)


if __name__ == "__main__":
    unittest.main()
