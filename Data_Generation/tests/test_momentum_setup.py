from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nl_rf_agent.ads_interface.ads_config import ADSInstall
from nl_rf_agent.ads_interface.create_layout_from_pixels import _add_layout_pin
from nl_rf_agent.ads_interface.momentum_setup import (
    DEFAULT_SUBSTRATE_NAME,
    _copy_internal_momentum_outputs,
    _repair_momentum_port_layers,
    _write_momentum_writer_macro,
    _write_em_setup_view,
    _write_explicit_point_stimulus,
    _write_materials_database,
    _run_ads_macro,
    _write_ro4003c_substrate,
)


class MomentumSetupArtifactTests(unittest.TestCase):
    def test_layout_pin_is_created_on_metal_layer(self) -> None:
        class FakePinFig:
            net = None

        class FakeDesign:
            def __init__(self) -> None:
                self.added_terms = []
                self.added_dots = []
                self.added_pins = []

            def add_numbered_term(self, net, name, number):
                term = {"net": net, "name": name, "number": number}
                self.added_terms.append(term)
                return term

            def add_dot(self, layer, loc):
                self.added_dots.append((layer, loc))
                return FakePinFig()

            def add_pin(self, term, pin_fig, *, angle=0.0):
                self.added_pins.append((term, pin_fig, angle))
                return {"term": term, "pin_fig": pin_fig, "angle": angle}

        design = FakeDesign()
        layer = object()
        net = object()

        pin = _add_layout_pin(
            design,
            layer,
            net,
            {"name": "P1", "port": 1, "x_mm": -15.0, "y_mm": 0.0, "angle_deg": 180.0},
        )

        self.assertEqual(design.added_dots, [(layer, (-15.0, 0.0))])
        self.assertIs(pin["pin_fig"].net, net)
        self.assertEqual(design.added_terms[0]["name"], "P1")
        self.assertEqual(design.added_terms[0]["number"], 1)
        self.assertEqual(design.added_pins[0][2], 180.0)

    def test_writes_ro4003c_substrate_and_materials(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            library_dir = Path(tmp)
            substrate_cfg = {
                "er": 3.55,
                "loss_tangent": 0.0027,
                "height_mm": 0.508,
                "copper_thickness_um": 35.0,
            }
            materials = _write_materials_database(library_dir, substrate_cfg)
            substrate = _write_ro4003c_substrate(library_dir, DEFAULT_SUBSTRATE_NAME, substrate_cfg)

            self.assertIn("Rogers_RO4003C", materials.read_text(encoding="utf-8"))
            text = substrate.read_text(encoding="utf-8")
            self.assertIn('PURPOSE_TREATMENT="USE_ALL_EXCEPT_SPECIFIED"', text)
            self.assertIn('groundplane="1"', text)
            self.assertIn('layer="1"', text)
            self.assertIn('processRole="1"', text)
            self.assertIn('thick="0.508"', text)
            self.assertIn('thickunit="millimeter"', text)

    def test_writes_em_setup_and_explicit_stimulus(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            library_dir = tmp_path / "rf_pixel_dataset"
            view = _write_em_setup_view(
                workspace_dir=tmp_path,
                library_dir=library_dir,
                library_name="rf_pixel_dataset",
                cell_name="000000000000",
                layout_view="layout",
                em_setup_view="momentum_coarse",
                substrate_ref="rf_pixel_dataset:ro4003c_0p508mm",
                simulation_dir=tmp_path / "ads_simulation",
                frequency_plan={"start_Hz": 1e9, "stop_Hz": 10e9, "points": 201},
                ports=[
                    {"name": "P1", "port": 1},
                    {"name": "P2", "port": 2},
                ],
                dataset_name="000000000000",
            )
            state = (view / "emStateFile.xml").read_text(encoding="utf-8")
            self.assertIn("<startFreq>1</startFreq>", state)
            self.assertIn("<stopFreq>10</stopFreq>", state)
            self.assertIn("<stdItem>P1</stdItem>", state)
            self.assertIn("<layerIdName>cond:drawing</layerIdName>", state)
            self.assertIn("<shapeType>point</shapeType>", state)
            self.assertIn("<PortView version=\"1.2\">", state)
            self.assertTrue((view / "master.tag").exists())

            stim = tmp_path / "proj.sti"
            _write_explicit_point_stimulus(stim, {"start_Hz": 1e9, "stop_Hz": 3e9, "points": 3})
            self.assertEqual(stim.read_text(encoding="utf-8"), "PT 1;\nPT 2;\nPT 3;\n")

    def test_writes_ads_macro_for_native_momentum_writer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            macro = _write_momentum_writer_macro(
                macro_path=tmp_path / "write_momentum_inputs.ael",
                workspace_dir=tmp_path / "workspace_wrk",
                library_name="rf_pixel_dataset",
                cell_name="000000000000",
                em_setup_view="momentum_coarse",
                simulation_dir=tmp_path / "ads_simulation",
                status_path=tmp_path / "ads_simulation" / "write.status",
            )
            text = macro.read_text(encoding="utf-8")
            self.assertIn("dex_em_writeSimulationFiles", text)
            self.assertIn('"rf_pixel_dataset:000000000000:layout"', text)
            self.assertIn("db_find_design_context_from_name", text)
            self.assertNotIn("\\workspace_wrk", text)
            self.assertNotIn("\\ads_simulation", text)

    def test_ads_macro_launch_failure_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            install = ADSInstall(
                root=root,
                ads_exe=root / "bin" / "ads.exe",
                python_exe=root / "tools" / "python" / "python.exe",
                momentum_wrapper=root / "bin" / "adsMomWrapper.bat",
            )
            sim_dir = root / "sim"
            sim_dir.mkdir()
            macro = sim_dir / "write_momentum_inputs.ael"
            macro.write_text("", encoding="utf-8")
            with patch("subprocess.Popen", side_effect=OSError(8, "Not enough memory resources")):
                result = _run_ads_macro(
                    install,
                    macro,
                    status_path=sim_dir / "status.txt",
                    simulation_dir=sim_dir,
                    project_name="proj",
                    timeout_s=1,
                )
            self.assertIn("ADS macro launch failed", result)
            self.assertIn("Not enough memory resources", result)

    def test_copies_internal_ads_momentum_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            internal = root / "workspace" / "simulation" / "lib" / "cell" / "layout" / "setup_MoM"
            internal.mkdir(parents=True)
            for name in ("proj.ltd", "proj.sti", "proj_a"):
                (internal / name).write_text(name, encoding="utf-8")
            (internal / "emStateFile.xml").write_text("<state/>", encoding="utf-8")
            target = root / "sim"

            copied = _copy_internal_momentum_outputs(
                workspace_dir=root / "workspace",
                library_name="lib",
                cell_name="cell",
                layout_view="layout",
                em_setup_view="setup",
                simulation_dir=target,
                project_name="proj",
            )

            self.assertEqual(copied, ["proj.ltd", "proj.sti", "proj_a"])
            self.assertTrue((target / "proj.ltd").exists())
            self.assertTrue((target / "emStateFile.xml").exists())

    def test_repairs_exported_momentum_port_layers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sim_dir = Path(tmp)
            (sim_dir / "proj.pin").write_text(
                """<?xml version="1.0" encoding="UTF-8"?>
<pin_list version="1.0">
  <pin><layout><shape><layer>0</layer><purpose>0</purpose></shape></layout></pin>
</pin_list>
""",
                encoding="utf-8",
            )
            (sim_dir / "emStateFile.xml").write_text(
                """<?xml version="1.0" encoding="UTF-8"?>
<EmSimSetup>
  <PinShapeDef version="1.0">
    <layerNum>0</layerNum>
    <purposeNum>0</purposeNum>
    <layerIdName>default:drawing</layerIdName>
  </PinShapeDef>
</EmSimSetup>
""",
                encoding="utf-8",
            )

            repaired = _repair_momentum_port_layers(sim_dir, "proj")

            self.assertEqual(repaired, ["proj.pin", "emStateFile.xml"])
            self.assertIn("<layer>1</layer>", (sim_dir / "proj.pin").read_text(encoding="utf-8"))
            self.assertIn("<purpose>-1</purpose>", (sim_dir / "proj.pin").read_text(encoding="utf-8"))
            state = (sim_dir / "emStateFile.xml").read_text(encoding="utf-8")
            self.assertIn("<layerNum>1</layerNum>", state)
            self.assertIn("<purposeNum>-1</purposeNum>", state)
            self.assertIn("<layerIdName>cond:drawing</layerIdName>", state)


if __name__ == "__main__":
    unittest.main()
