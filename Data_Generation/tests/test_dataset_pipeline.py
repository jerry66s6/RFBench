from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nl_rf_agent.ads_interface.run_momentum_batch import _missing_momentum_inputs, filter_jobs_for_rerun, run_momentum_batch
from nl_rf_agent.ads_interface.momentum_runner import MomentumJob, _clear_stale_momentum_reports, set_momentum_max_threads
from nl_rf_agent.ads_interface.sync_momentum_inputs import sync_momentum_inputs
from nl_rf_agent.dataset.collect_ads_results import collect_ads_results
from nl_rf_agent.dataset.parse_citifile import read_momentum_citifile
from nl_rf_agent.dataset.qc_report import generate_qc_report
from nl_rf_agent.dataset.refresh_ads_jobs import refresh_ads_jobs
from nl_rf_agent.dataset.run_ads_dataset_pipeline import _parse_steps


class DatasetPipelineTests(unittest.TestCase):
    def _write_collected_design(self, dataset_dir: Path, design_id: str, distribution: str = "unit_test") -> Path:
        design_dir = dataset_dir / "designs" / design_id
        design_dir.mkdir(parents=True)
        image = np.zeros((4, 4), dtype=np.uint8)
        image[1:3, :] = 1
        freq = np.asarray([1e9, 2e9], dtype=np.float64)
        s = np.zeros((2, 2, 2), dtype=np.complex64)
        s[:, 0, 0] = [0.1, 0.2]
        s[:, 1, 1] = [0.1, 0.2]
        s[:, 1, 0] = [0.8, 0.7]
        s[:, 0, 1] = [0.8, 0.7]
        mag_db = 20 * np.log10(np.maximum(np.abs(s), 1e-12)).astype(np.float32)
        np.save(design_dir / "image_binary.npy", image)
        np.savez_compressed(
            design_dir / "sparameters.npz",
            freq_Hz=freq,
            s_real=s.real.astype(np.float32),
            s_imag=s.imag.astype(np.float32),
            s_mag_db=mag_db,
            s_phase_rad=np.angle(s).astype(np.float32),
        )
        (design_dir / "ads_job.json").write_text(
            json.dumps({"design_id": design_id, "simulation_dir": str((design_dir / "ads_simulation").resolve())}),
            encoding="utf-8",
        )
        (design_dir / "metadata.json").write_text(
            json.dumps(
                {
                    "design_id": design_id,
                    "distribution": distribution,
                    "geometry": {"grid_n": 4},
                    "topology": {"fill_ratio": float(image.mean()), "valid": True, "feed_contact_rows": [1, 2]},
                }
            ),
            encoding="utf-8",
        )
        (design_dir / "sparameter_qc.json").write_text(
            json.dumps(
                {
                    "passivity_flag": True,
                    "finite_values": True,
                    "max_singular_value": 0.9,
                    "reciprocity_error": 0.0,
                    "num_frequency_points": 2,
                }
            ),
            encoding="utf-8",
        )
        (design_dir / "ads_result_collect_status.json").write_text(
            json.dumps({"source_format": "unit_test", "status": "sparameters_collected"}),
            encoding="utf-8",
        )
        return design_dir

    def test_parse_pipeline_steps(self) -> None:
        self.assertEqual(_parse_steps("designs,layouts"), ["designs", "layouts"])
        self.assertIn("collect", _parse_steps("all"))
        with self.assertRaises(ValueError):
            _parse_steps("designs,unknown")

    def test_missing_momentum_inputs_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sim_dir = Path(tmp)
            (sim_dir / "proj.ltd").write_text("", encoding="utf-8")
            job = MomentumJob(simulation_dir=sim_dir)
            missing = _missing_momentum_inputs(job)
            self.assertIn("proj.sti", missing)
            self.assertNotIn("proj.ltd", missing)

    def test_filter_jobs_for_failed_rerun_skips_completed_jobs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            completed = root / "designs" / "000000000000"
            failed = root / "designs" / "000000000001"
            never_run = root / "designs" / "000000000002"
            for design in (completed, failed, never_run):
                design.mkdir(parents=True)
                (design / "ads_job.json").write_text("{}", encoding="utf-8")
            (completed / "ads_momentum_run_status.json").write_text(
                json.dumps({"status": "momentum_run_complete", "ok": True}),
                encoding="utf-8",
            )
            (failed / "ads_momentum_run_status.json").write_text(
                json.dumps({"status": "momentum_run_failed", "ok": False}),
                encoding="utf-8",
            )
            jobs = [completed / "ads_job.json", failed / "ads_job.json", never_run / "ads_job.json"]

            rerun = filter_jobs_for_rerun(jobs, only_failed=True)
            rerun_with_never_run = filter_jobs_for_rerun(jobs, only_failed=True, include_never_run=True)

            self.assertEqual(rerun, [failed / "ads_job.json"])
            self.assertEqual(rerun_with_never_run, [failed / "ads_job.json", never_run / "ads_job.json"])

    def test_run_momentum_batch_rejects_invalid_parallel_job_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run_momentum_batch(Path(tmp), only_failed=True, parallel_jobs=0)

    def test_generate_qc_report_from_collected_npz(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset_dir = Path(tmp) / "dataset"
            self._write_collected_design(dataset_dir, "000000000000")
            self._write_collected_design(dataset_dir, "000000000001", distribution="other")

            result = generate_qc_report(dataset_dir, sample_count=1)

            self.assertEqual(result["count"], 2)
            self.assertTrue((Path(result["report_dir"]) / "summary.json").exists())
            self.assertTrue((Path(result["report_dir"]) / "per_design_summary.csv").exists())
            self.assertIn(result["plot_status"], {"written", "skipped_matplotlib_unavailable"})

    def test_clear_stale_momentum_reports_only_removes_logs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sim_dir = Path(tmp)
            for name in ("proj.log", "proj.mrp", "proj.ltd", "proj.pin"):
                (sim_dir / name).write_text(name, encoding="utf-8")

            removed = _clear_stale_momentum_reports(sim_dir, "proj")

            self.assertEqual(removed, ["proj.log", "proj.mrp"])
            self.assertFalse((sim_dir / "proj.log").exists())
            self.assertFalse((sim_dir / "proj.mrp").exists())
            self.assertTrue((sim_dir / "proj.ltd").exists())
            self.assertTrue((sim_dir / "proj.pin").exists())

    def test_set_momentum_max_threads_updates_proj_opt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sim_dir = Path(tmp)
            opt = sim_dir / "proj.opt"
            opt.write_text("MODELTYPESTRIP 3;\nmaxThreads 0;\n", encoding="utf-8")

            changed = set_momentum_max_threads(sim_dir, "proj", 16)

            self.assertTrue(changed)
            self.assertIn("maxThreads 16;", opt.read_text(encoding="utf-8"))

    def test_collect_touchstone_outputs_npz_and_qc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            design_dir = root / "designs" / "000000000000"
            results_dir = design_dir / "ads_results"
            results_dir.mkdir(parents=True)
            job = {
                "design_id": "000000000000",
                "simulation_dir": str((design_dir / "ads_simulation").resolve()),
                "expected_outputs": {"touchstone": "000000000000.s2p"},
            }
            (design_dir / "ads_job.json").write_text(json.dumps(job), encoding="utf-8")
            (design_dir / "metadata.json").write_text(json.dumps({"distribution": "unit_test"}), encoding="utf-8")
            (results_dir / "000000000000.s2p").write_text(
                "# GHZ S RI R 50\n"
                "1.0 0.1 0 0.8 0 0.8 0 0.1 0\n"
                "2.0 0.2 0 0.7 0 0.7 0 0.2 0\n",
                encoding="utf-8",
            )

            results = collect_ads_results(root)

            self.assertEqual(results[0]["status"], "sparameters_collected")
            self.assertTrue((design_dir / "sparameters.npz").exists())
            self.assertTrue((design_dir / "sparameter_qc.json").exists())
            self.assertTrue((root / "ads_results_index.csv").exists())
            with np.load(design_dir / "sparameters.npz") as data:
                self.assertEqual(data["s_real"].shape, (2, 2, 2))

    def test_collect_momentum_citifile_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            design_dir = root / "designs" / "000000000000"
            sim_dir = design_dir / "ads_simulation"
            sim_dir.mkdir(parents=True)
            job = {
                "design_id": "000000000000",
                "simulation_dir": str(sim_dir.resolve()),
                "expected_outputs": {"citifile": "proj.cti"},
            }
            (design_dir / "ads_job.json").write_text(json.dumps(job), encoding="utf-8")
            (design_dir / "metadata.json").write_text(json.dumps({"distribution": "unit_test"}), encoding="utf-8")
            citi = sim_dir / "proj.cti"
            citi.write_text(
                "CITIFILE A.01.01\n"
                "CONSTANT NBR_OF_PORTS 2\n"
                "VAR freq MAG 2\n"
                "DATA S[1,1] RI\n"
                "DATA S[1,2] RI\n"
                "DATA S[2,1] RI\n"
                "DATA S[2,2] RI\n"
                "VAR_LIST_BEGIN\n"
                " 1000000000\n"
                " 2000000000\n"
                "VAR_LIST_END\n"
                "BEGIN\n 0.1,0\n 0.2,0\nEND\n"
                "BEGIN\n 0.7,0\n 0.6,0\nEND\n"
                "BEGIN\n 0.7,0\n 0.6,0\nEND\n"
                "BEGIN\n 0.1,0\n 0.2,0\nEND\n",
                encoding="utf-8",
            )

            parsed = read_momentum_citifile(citi)
            results = collect_ads_results(root)

            self.assertEqual(parsed.s_complex.shape, (2, 2, 2))
            self.assertEqual(results[0]["status"], "sparameters_collected")
            self.assertEqual(results[0]["source_format"], "citifile")
            self.assertTrue((design_dir / "sparameters.npz").exists())

    def test_refresh_ads_jobs_updates_frequency_and_layer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = {
                "name": "unit",
                "frequency": {"start_GHz": 1.0, "stop_GHz": 10.0, "points": 201},
                "substrate": {
                    "name": "Rogers RO4003C",
                    "er": 3.55,
                    "loss_tangent": 0.0027,
                    "height_mm": 0.508,
                    "copper_thickness_um": 35.0,
                    "ground": "full_bottom_ground",
                },
            }
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            dataset_dir = root / "dataset"
            design_dir = dataset_dir / "designs" / "000000000000"
            design_dir.mkdir(parents=True)
            (design_dir / "ads_job.json").write_text(
                json.dumps(
                    {
                        "design_id": "000000000000",
                        "substrate": {},
                        "geometry": {"metal_layer": "cond"},
                        "frequency_plan": {"start_Hz": 1e9, "stop_Hz": 20e9, "points": 201},
                    }
                ),
                encoding="utf-8",
            )
            (design_dir / "metadata.json").write_text(
                json.dumps({"frequency": {"stop_GHz": 20.0}, "substrate": {}}),
                encoding="utf-8",
            )

            status = refresh_ads_jobs(dataset_dir, config_path)
            job = json.loads((design_dir / "ads_job.json").read_text(encoding="utf-8"))
            metadata = json.loads((design_dir / "metadata.json").read_text(encoding="utf-8"))

            self.assertEqual(status["count"], 1)
            self.assertEqual(job["geometry"]["metal_layer"], "cond:drawing")
            self.assertEqual(job["frequency_plan"]["stop_Hz"], 10e9)
            self.assertEqual(metadata["frequency"]["stop_GHz"], 10.0)

    def test_sync_momentum_inputs_copies_ads_internal_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset_dir = root / "dataset"
            design_dir = dataset_dir / "designs" / "000000000000"
            internal = (
                design_dir
                / "ads_workspace"
                / "simulation"
                / "rf_pixel_dataset"
                / "000000000000"
                / "layout"
                / "momentum_coarse_MoM"
            )
            internal.mkdir(parents=True)
            for name in ("proj.ltd", "proj.sti", "proj.opt", "proj_a", "proj.prt", "proj.cfg"):
                (internal / name).write_text(name, encoding="utf-8")
            (internal / "proj.pin").write_text(
                """<?xml version="1.0" encoding="UTF-8"?>
<pin_list version="1.0">
  <pin><layout><shape><layer>0</layer><purpose>-1</purpose></shape></layout></pin>
</pin_list>
""",
                encoding="utf-8",
            )
            (internal / "emStateFile.xml").write_text(
                """<?xml version="1.0" encoding="UTF-8"?>
<EmSimSetup>
  <PinShapeDef version="1.0">
    <layerNum>0</layerNum>
    <purposeNum>-1</purposeNum>
    <layerIdName>default:drawing</layerIdName>
  </PinShapeDef>
</EmSimSetup>
""",
                encoding="utf-8",
            )
            job = {
                "design_id": "000000000000",
                "workspace_dir": str((design_dir / "ads_workspace").resolve()),
                "simulation_dir": str((design_dir / "ads_simulation").resolve()),
                "library": "rf_pixel_dataset",
                "cell": "000000000000",
                "layout_view": "layout",
                "em_setup": "momentum_coarse",
                "project_name": "proj",
                "substrate": {"ads_substrate_name": "ro4003c_0p508mm"},
                "frequency_plan": {"start_Hz": 1e9, "stop_Hz": 3e9, "points": 3},
            }
            (design_dir / "ads_job.json").write_text(json.dumps(job), encoding="utf-8")

            results = sync_momentum_inputs(dataset_dir)

            self.assertTrue(results[0]["ok"])
            self.assertTrue((design_dir / "ads_simulation" / "proj.ltd").exists())
            self.assertIn("synced_from_ads_internal_workspace", results[0]["ael_result"])
            self.assertIn("explicit_point_stimulus=written", results[0]["ael_result"])
            self.assertIn("emStateFile.xml", results[0]["ael_result"])
            self.assertIn("proj.pin", results[0]["ael_result"])
            self.assertEqual(
                (design_dir / "ads_simulation" / "proj.sti").read_text(encoding="utf-8"),
                "PT 1;\nPT 2;\nPT 3;\n",
            )
            self.assertIn("<layer>1</layer>", (design_dir / "ads_simulation" / "proj.pin").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
