from __future__ import annotations

import argparse
import json
from pathlib import Path

from .ads_config import ADSInstall


def _load_job(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _add_layout_pin(design, layer, signal_net, port: dict):
    """Add an EM port pin figure on the simulated metal layer."""

    loc = (float(port["x_mm"]), float(port["y_mm"]))
    term = design.add_numbered_term(signal_net, str(port["name"]), int(port["port"]))
    pin_fig = design.add_dot(layer, loc)
    pin_fig.net = signal_net
    return design.add_pin(term, pin_fig, angle=float(port.get("angle_deg", 0.0)))


def create_ads_layout_from_job(job_json: Path, ads_root: Path | None = None) -> dict:
    """Create an ADS layout from a generated pixel ADS job manifest.

    This uses the ADS Design Environment Python API and should be run with the
    ADS-bundled Python after HPEESOF_DIR is set. It creates the workspace,
    library, layout rectangles, feed metal and layout pins. EM setup/substrate
    configuration is intentionally kept as the next integration step because
    Momentum setup details are more version-sensitive than raw layout creation.
    """

    job_json = Path(job_json).resolve()
    install = ADSInstall.detect(ads_root)
    install.apply_to_current_process()

    from keysight.ads import de

    job = _load_job(job_json)
    workspace_dir = Path(job["workspace_dir"])
    library_name = job["library"]
    library_dir = workspace_dir / library_name
    cell_name = job["cell"]
    metal_layer_name = job["geometry"].get("metal_layer", "cond:drawing")
    if metal_layer_name == "cond":
        metal_layer_name = "cond:drawing"

    workspace_dir.parent.mkdir(parents=True, exist_ok=True)
    if workspace_dir.exists() and not de.directory_might_be_workspace(workspace_dir):
        try:
            workspace_dir.rmdir()
        except OSError as exc:
            raise RuntimeError(
                f"{workspace_dir} exists but is not an ADS workspace. "
                "Move it aside or use a fresh workspace path."
            ) from exc

    if not de.directory_might_be_workspace(workspace_dir):
        workspace = de.create_workspace(workspace_dir)
    else:
        workspace = de.Workspace(workspace_dir)
    workspace.open(force=True)

    try:
        if not library_dir.exists():
            library = de.Library.create(library_name, library_dir)
            library.create_layout_tech_std_ads("millimeter", 1000)
        else:
            if library_name not in workspace.library_names:
                workspace.add_library(library_name, library_dir, de.LibraryMode.NON_SHARED)
            library = de.Library.get(library_name)

        layout_view = job.get("layout_view", "layout")
        if de.cellview_exists(library_name, cell_name, layout_view):
            design = workspace.design((library_name, cell_name, layout_view), de.db.DesignMode.WRITE)
            design.clear_design()
        else:
            design = de.db_uu.create_layout((library_name, cell_name, layout_view))
        layer = design.create_layer_id(metal_layer_name)

        def add_rect(rect: dict) -> None:
            design.add_rectangle(
                layer,
                (float(rect["x0_mm"]), float(rect["y0_mm"])),
                (float(rect["x1_mm"]), float(rect["y1_mm"])),
            )

        for rect in job["geometry"]["pixel_rectangles"]:
            add_rect(rect)
        for rect in job["geometry"]["feed_rectangles"]:
            add_rect(rect)

        signal_net = design.add_net("signal")
        for port in job["geometry"]["port_locations"]:
            _add_layout_pin(design, layer, signal_net, port)

        design.save_design()
    finally:
        if de.workspace_is_open():
            de.close_workspace()

    result = {
        "status": "layout_created",
        "workspace_dir": str(workspace_dir.resolve()),
        "library": library_name,
        "cell": cell_name,
        "layout_view": job.get("layout_view", "layout"),
    }
    status_path = job_json.parent / "ads_layout_status.json"
    status_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create an ADS layout from a generated pixel job manifest.")
    parser.add_argument("job_json", type=Path)
    parser.add_argument("--ads-root", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = create_ads_layout_from_job(args.job_json, args.ads_root)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
