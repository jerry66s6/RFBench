from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from xml.sax.saxutils import escape

from .ads_config import ADSInstall


DEFAULT_SUBSTRATE_NAME = "ro4003c_0p508mm"
DEFAULT_EM_SETUP_VIEW = "momentum_coarse"
EM_SETUP_MASTER_TAG = "-- Master.tag File, Rev:1.0\neesof_em_setup.file\n"
EXPECTED_MOMENTUM_INPUTS = ("proj.ltd", "proj.sti", "proj.opt", "proj_a", "proj.prt", "proj.pin", "proj.cfg")
DEFAULT_ADS_MACRO_TIMEOUT_S = 300


@dataclass(frozen=True)
class MomentumSetupResult:
    status: str
    workspace_dir: str
    library: str
    cell: str
    layout_view: str
    em_setup_view: str
    substrate_name: str
    simulation_dir: str
    project_name: str
    files_written: list[str]
    missing_files: list[str]
    ael_result: str | None = None

    @property
    def ok(self) -> bool:
        return not self.missing_files

    def as_dict(self) -> dict:
        return asdict(self) | {"ok": self.ok}


def _load_job(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _xml(value: object) -> str:
    return escape(str(value), {'"': "&quot;"})


def _ads_path(path: Path | str) -> str:
    return str(path).replace("\\", "/")


def _ael_string(value: Path | str) -> str:
    return json.dumps(_ads_path(value))


def _substrate_ads_name(job: dict) -> str:
    substrate = job.get("substrate", {})
    return str(substrate.get("ads_substrate_name") or job.get("ads_substrate_name") or DEFAULT_SUBSTRATE_NAME)


def _em_setup_view_name(job: dict) -> str:
    return str(job.get("em_setup", DEFAULT_EM_SETUP_VIEW))


def _ghz(value_hz: float) -> float:
    return float(value_hz) / 1e9


def _write_materials_database(library_dir: Path, substrate_cfg: dict) -> Path:
    """Write the local material database used by the generated substrate."""

    er = float(substrate_cfg.get("er", 3.55))
    loss = float(substrate_cfg.get("loss_tangent", 0.0027))
    materials = f"""<!DOCTYPE Materials>
<Materials>
    <Conductors>
        <Conductor parmtype="1" imag="" name="Copper" real="5.8e7 Siemens/m" thermal_conductivity="401" heat_capacity="2.49E+06"/>
    </Conductors>
    <Dielectrics>
        <Dielectric loss_type="1" mur_real="1" lowfreq="1 KHz" valuefreq="10.0 GHz" er_imag="" highfreq="1 THz" er_loss="{loss:g}" name="Rogers_RO4003C" er_real="{er:g}" mur_imag=""/>
        <Dielectric loss_type="1" mur_real="1" lowfreq="1 KHz" valuefreq="1 GHz" er_imag="" highfreq="1 THz" er_loss="0" name="AIR" er_real="1.0" mur_imag=""/>
    </Dielectrics>
    <Semiconductors/>
    <Superconductors/>
    <roughness/>
</Materials>
"""
    path = library_dir / "materials.matdb"
    path.write_text(materials, encoding="utf-8")
    return path


def _write_ro4003c_substrate(library_dir: Path, substrate_name: str, substrate_cfg: dict, metal_layer_num: int = 1) -> Path:
    """Write an ADS .subst file for the first RO4003C microstrip template."""

    height_mm = float(substrate_cfg.get("height_mm", 0.508))
    copper_um = float(substrate_cfg.get("copper_thickness_um", 35.0))
    substrate_xml = f"""<!DOCTYPE Substrate>
<SubstrateModel>
    <stack BAL_TYPE="NONE" PURPOSE_TREATMENT="USE_ALL_EXCEPT_SPECIFIED" SPECIFIED_PURPOSES="" BAL_NUM="0">
        <material materialname="AIR" BAL_TYPE="INHERIT" BAL_NUM="0"/>
        <interface thick="0" thickunit="millimeter" groundplane="1" materialname="PERFECT_CONDUCTOR" BAL_TYPE="NONE" BAL_NUM="0"/>
        <material thick="{height_mm:g}" thickunit="millimeter" materialname="Rogers_RO4003C" BAL_TYPE="INHERIT" BAL_NUM="0"/>
        <interface thick="" thickunit="micron" materialname="" BAL_TYPE="INHERIT" BAL_NUM="0"/>
        <material materialname="AIR" BAL_TYPE="INHERIT" BAL_NUM="0"/>
    </stack>
    <layers>
        <layer layer="{int(metal_layer_num)}" expand="1" index="1" bottomrough="" thick="{copper_um:g}" subtype="0" thickunit="micron" sheet="0" pinsOnly="0" toprough="" materialname="Copper" negative="0" processRole="1" precedence="0" angle="90"/>
    </layers>
    <vias/>
    <substrates/>
</SubstrateModel>
"""
    path = library_dir / f"{substrate_name}.subst"
    path.write_text(substrate_xml, encoding="utf-8")
    return path


def _format_pts_freq(points: int) -> str:
    return f"{int(points)} (max)"


def _pin_xml(port: dict) -> str:
    name = _xml(port["name"])
    num = int(port["port"])
    x_m = float(port.get("x_mm", 0.0)) / 1000.0
    y_m = float(port.get("y_mm", 0.0)) / 1000.0
    return f"""          <Pin version="1.1">
            <pinName>{name}</pinName>
            <netName>signal</netName>
            <pinNum>{num}</pinNum>
            <toolInfo/>
            <compInfo/>
            <shapes>
              <PinShapeDef version="1.0">
                <layerNum>1</layerNum>
                <purposeNum>-1</purposeNum>
                <layerIdName>cond:drawing</layerIdName>
                <shapeType>point</shapeType>
                <points>
                  <stdItem>{x_m:g}:{y_m:g}</stdItem>
                </points>
              </PinShapeDef>
            </shapes>
            <deltaGapInfo/>
          </Pin>"""


def _port_xml(port: dict) -> str:
    name = _xml(port["name"])
    num = int(port["port"])
    return f"""          <Port version="1.3">
            <portNum>{num}</portNum>
            <portName>{name}</portName>
            <refImpedance>50:0</refImpedance>
            <feedType>Auto</feedType>
            <refoffset>0</refoffset>
            <termType>2</termType>
            <gndLayer></gndLayer>
            <PlusPinNames>
              <stdItem>{name}</stdItem>
            </PlusPinNames>
            <MinusPinNames>
              <stdItem>::__GND__</stdItem>
            </MinusPinNames>
          </Port>"""


def _write_em_setup_view(
    *,
    workspace_dir: Path,
    library_dir: Path,
    library_name: str,
    cell_name: str,
    layout_view: str,
    em_setup_view: str,
    substrate_ref: str,
    simulation_dir: Path,
    frequency_plan: dict,
    ports: list[dict],
    dataset_name: str,
) -> Path:
    """Create the ADS EM setup view files used by dex_em_writeSimulationFiles."""

    start_ghz = _ghz(float(frequency_plan["start_Hz"]))
    stop_ghz = _ghz(float(frequency_plan["stop_Hz"]))
    points = int(frequency_plan.get("points", 201))
    port_defs = "\n".join(_port_xml(port) for port in ports)
    pin_defs = "\n".join(_pin_xml(port) for port in ports)
    view_dir = library_dir / cell_name / em_setup_view
    view_dir.mkdir(parents=True, exist_ok=True)
    (view_dir / "master.tag").write_text(EM_SETUP_MASTER_TAG, encoding="utf-8")
    (view_dir / "eesof_em_setup.file").write_text("", encoding="utf-8")

    em_state = f"""<EmSimSetup version="1.0">
  <MainWindow version="1.0">
    <SelectedTreeItemIndex>0</SelectedTreeItemIndex>
    <CalculationType>4</CalculationType>
    <EMComponent version="1.0">
      <OutputEmModel version="1.0">
        <modelName>emModel</modelName>
        <appendText>False</appendText>
        <useLayoutViewName>False</useLayoutViewName>
        <useSimSetupViewName>False</useSimSetupViewName>
        <useSimType>False</useSimType>
        <useThisText>False</useThisText>
        <thisText></thisText>
        <autoCreateEMModel>False</autoCreateEMModel>
        <includeSParamDataOnly>True</includeSParamDataOnly>
      </OutputEmModel>
      <OutputEmSymbol version="1.0">
        <symbolName></symbolName>
        <symbolIsBlackBox>False</symbolIsBlackBox>
        <sizeDefinitionType>0</sizeDefinitionType>
        <sizeDefinitionNbrOfUnits>1</sizeDefinitionNbrOfUnits>
        <addRefPin>False</addRefPin>
        <autoCreateSymbol>False</autoCreateSymbol>
      </OutputEmSymbol>
    </EMComponent>
    <MomLayout version="1.0">
      <workspaceText>{_xml(_ads_path(workspace_dir))}</workspaceText>
      <libraryText>{_xml(library_name)}</libraryText>
      <cellText>{_xml(cell_name)}</cellText>
      <viewText>{_xml(layout_view)}</viewText>
    </MomLayout>
    <MomOptions version="1.0">
      <selectedOption>(:-Factory-:)</selectedOption>
      <latestPredefinedOption></latestPredefinedOption>
      <optionsMap/>
      <MomOptionDef version="1.0">
        <optionName>(:-Factory-:)</optionName>
        <readOnlyData>False</readOnlyData>
        <OptionsTabIndex>0</OptionsTabIndex>
        <SubstrateTabIndex>0</SubstrateTabIndex>
        <MeshTabIndex>0</MeshTabIndex>
        <MomSimOptDescription version="1.0">
          <description>Generated coarse Momentum setup for RF pixel dataset creation.</description>
        </MomSimOptDescription>
        <MomSimOptExpert version="1.0">
          <MomSimOptExpertMap/>
        </MomSimOptExpert>
        <MomSimOptMeshGlobal version="1.0">
          <MeshDensityMaxCellsizeEnabled>False</MeshDensityMaxCellsizeEnabled>
          <MeshDensityMaxCellsize>0</MeshDensityMaxCellsize>
          <MeshDensityMaxCellsizeUnit>8</MeshDensityMaxCellsizeUnit>
          <MeshDensityCpW>20</MeshDensityCpW>
          <MeshDensityCpWHighestSimFreq>True</MeshDensityCpWHighestSimFreq>
          <MeshDensityCpWFreq>0</MeshDensityCpWFreq>
          <MeshDensityCpWFreqUnit>3</MeshDensityCpWFreqUnit>
          <EdgeMeshEnabled>True</EdgeMeshEnabled>
          <EdgeMeshAutoDetermine>True</EdgeMeshAutoDetermine>
          <EdgeMeshEdgeWidth>0</EdgeMeshEdgeWidth>
          <EdgeMeshEdgeWidthUnit>8</EdgeMeshEdgeWidthUnit>
          <TLMeshEnabled>False</TLMeshEnabled>
          <TLMeshCellsInWidth>0</TLMeshCellsInWidth>
          <MeshReductionEnabled>True</MeshReductionEnabled>
          <ThinLayerOverlapExtractionEnabled>True</ThinLayerOverlapExtractionEnabled>
        </MomSimOptMeshGlobal>
        <MomSimOptMeshLayerSpec version="1.0">
          <MomSimOptMeshLayerSpecMap/>
        </MomSimOptMeshLayerSpec>
        <MomSimOptMeshShape version="1.0"/>
        <MomSimOptSimulation version="1.0">
          <MatrixSolveMethod>0</MatrixSolveMethod>
          <PortSolverEnabled>True</PortSolverEnabled>
        </MomSimOptSimulation>
        <MomSimOptSubstrateGlobal version="1.0">
          <MetalExpansion>0</MetalExpansion>
          <modelTypeForCurrentsThickConductor>1</modelTypeForCurrentsThickConductor>
          <modelTypeForCurrentsVia>1</modelTypeForCurrentsVia>
        </MomSimOptSubstrateGlobal>
        <MomSimOptSubstrateLayerSpec version="1.0">
          <MomSimOptSubstrateLayerSpecMap/>
        </MomSimOptSubstrateLayerSpec>
        <SimOptPreproc version="1.0">
          <HealLayout>True</HealLayout>
          <AutoDetermine>True</AutoDetermine>
          <SnapDistance>0</SnapDistance>
          <SnapDistanceUnit>8</SnapDistanceUnit>
          <MergeShapesTouchingEachOther>False</MergeShapesTouchingEachOther>
          <SimplifyLayout>True</SimplifyLayout>
          <SimplifyLayoutDisplacement>1</SimplifyLayoutDisplacement>
          <SimplifyLayoutDisplacementUnit>8</SimplifyLayoutDisplacementUnit>
          <SimplifyLayoutShrinkage>7.6</SimplifyLayoutShrinkage>
          <DiffConstraintForVias>False</DiffConstraintForVias>
          <DiffConstraintForViasDisplacement>1</DiffConstraintForViasDisplacement>
          <DiffConstraintForViasDisplacementUnit>8</DiffConstraintForViasDisplacementUnit>
          <DiffConstraintForViasShrinkage>7.6</DiffConstraintForViasShrinkage>
          <NeverChangeLines>False</NeverChangeLines>
          <NeverChangeLinesLength>0</NeverChangeLinesLength>
          <NeverChangeLinesLengthUnit>8</NeverChangeLinesLengthUnit>
          <SavePreprocMsgAsDRC>True</SavePreprocMsgAsDRC>
          <SavePreprocMsgAsDRCJobName>EmPpMsgs</SavePreprocMsgAsDRCJobName>
          <SavePreprocMsgAsDRCDRCLayer>-1</SavePreprocMsgAsDRCDRCLayer>
        </SimOptPreproc>
      </MomOptionDef>
    </MomOptions>
    <MomSimDataset version="1.0">
      <openDisplay>False</openDisplay>
      <templateName>S_Nport_Slider.ddt</templateName>
      <writeDataset>True</writeDataset>
      <datasetName>{_xml(dataset_name)}</datasetName>
    </MomSimDataset>
    <MomSimFreqTable version="1.0">
      <freqPlanMap>
        <keyName>1</keyName>
        <MomSimFreqTableDef version="1.0">
          <numFreq>1</numFreq>
          <typeFreq>0</typeFreq>
          <startFreq>{start_ghz:g}</startFreq>
          <stopFreq>{stop_ghz:g}</stopFreq>
          <ptsFreq>{_xml(_format_pts_freq(points))}</ptsFreq>
          <stepFreq>-1</stepFreq>
          <enableFreq>True</enableFreq>
          <startFreqUnit>GHz</startFreqUnit>
          <stopFreqUnit>GHz</stopFreqUnit>
          <stepFreqUnit></stepFreqUnit>
        </MomSimFreqTableDef>
      </freqPlanMap>
    </MomSimFreqTable>
    <MomSimReuseVisualization version="1.0">
      <reusePreviousResults>False</reusePreviousResults>
      <saveCurrentsInFile>False</saveCurrentsInFile>
    </MomSimReuseVisualization>
    <MomSubstrate version="1.1">
      <alternateSubstrate>False</alternateSubstrate>
      <fileName></fileName>
      <libSubstName>{_xml(substrate_ref)}</libSubstName>
    </MomSubstrate>
    <PortEditorDialog version="1.1">
      <autoSelect>True</autoSelect>
      <autoCenter>True</autoCenter>
      <autoZoom>False</autoZoom>
      <hideConnectedPins>False</hideConnectedPins>
      <dataScope>0</dataScope>
      <PinView version="1.1">
        <isSnapshotForInfoOnly>True</isSnapshotForInfoOnly>
        <Pins>
{pin_defs}
        </Pins>
      </PinView>
      <PortView version="1.2">
        <portCalibrationTypeOverride></portCalibrationTypeOverride>
        <isSnapshotForInfoOnly>True</isSnapshotForInfoOnly>
        <Ports>
{port_defs}
        </Ports>
      </PortView>
    </PortEditorDialog>
    <SimSetupOverview version="1.0">
      <simulator>0</simulator>
      <overview>Generated Momentum setup for ADS dataset automation.</overview>
    </SimSetupOverview>
    <SimulationResources2 version="1.0">
      <resourceType>LocalRemote</resourceType>
      <DistributedResources2 version="1.0">
        <parallelJobsForFreqSweep>1</parallelJobsForFreqSweep>
        <host>Local</host>
        <queue>- needs refresh -</queue>
        <submitUserEnabled>False</submitUserEnabled>
        <submitUser></submitUser>
        <emailNotificationEnabled>False</emailNotificationEnabled>
        <emailNotification></emailNotification>
        <jobNameEnabled>False</jobNameEnabled>
        <jobName></jobName>
        <shellCmdAtFinishEnabled>False</shellCmdAtFinishEnabled>
        <shellCmdAtFinish></shellCmdAtFinish>
        <resourceStrEnabled>False</resourceStrEnabled>
        <resourceStr></resourceStr>
        <startType>Now</startType>
        <startAtTimeValue></startAtTimeValue>
        <startAfterJobsValue></startAfterJobsValue>
        <expireType>Never</expireType>
        <expireAtOrAfterValue></expireAtOrAfterValue>
        <NumberOfThreads version="1.0">
          <autoDetermine>True</autoDetermine>
          <numberOfThreads>0</numberOfThreads>
        </NumberOfThreads>
        <ProcessPriority version="1.0">
          <priority>Normal</priority>
        </ProcessPriority>
        <SimulationDirectory version="1.0">
          <sharedLocal>False</sharedLocal>
          <customPath>{_xml(_ads_path(simulation_dir))}</customPath>
          <autoCreateSubDirPerJob>False</autoCreateSubDirPerJob>
        </SimulationDirectory>
      </DistributedResources2>
    </SimulationResources2>
  </MainWindow>
</EmSimSetup>
"""
    (view_dir / "emStateFile.xml").write_text(em_state, encoding="utf-8")
    return view_dir


def _write_explicit_point_stimulus(path: Path, frequency_plan: dict) -> None:
    """Replace proj.sti with an explicit point grid to make dataset samples uniform."""

    start_ghz = _ghz(float(frequency_plan["start_Hz"]))
    stop_ghz = _ghz(float(frequency_plan["stop_Hz"]))
    points = int(frequency_plan.get("points", 201))
    if points < 2:
        values = [start_ghz]
    else:
        step = (stop_ghz - start_ghz) / float(points - 1)
        values = [start_ghz + idx * step for idx in range(points)]
    text = "".join(f"PT {freq:.12g};\n" for freq in values)
    path.write_text(text, encoding="utf-8")


def _repair_momentum_port_layers(
    simulation_dir: Path,
    project_name: str,
    *,
    layer_num: int = 1,
    purpose_num: int = -1,
    layer_id_name: str = "cond:drawing",
) -> list[str]:
    """Repair ADS-exported pin metadata so Momentum ports are on top metal."""

    repaired: list[str] = []
    pin_path = simulation_dir / f"{project_name}.pin"
    if pin_path.exists():
        tree = ET.parse(pin_path)
        root = tree.getroot()
        changed = False
        for layer in root.findall(".//shape/layer"):
            if layer.text != str(layer_num):
                layer.text = str(layer_num)
                changed = True
        for purpose in root.findall(".//shape/purpose"):
            if purpose.text != str(purpose_num):
                purpose.text = str(purpose_num)
                changed = True
        if changed:
            tree.write(pin_path, encoding="UTF-8", xml_declaration=True)
            repaired.append(pin_path.name)

    state_path = simulation_dir / "emStateFile.xml"
    if state_path.exists():
        tree = ET.parse(state_path)
        root = tree.getroot()
        changed = False
        for shape in root.findall(".//PinShapeDef"):
            layer = shape.find("layerNum")
            if layer is not None and layer.text != str(layer_num):
                layer.text = str(layer_num)
                changed = True
            purpose = shape.find("purposeNum")
            if purpose is not None and purpose.text != str(purpose_num):
                purpose.text = str(purpose_num)
                changed = True
            layer_id = shape.find("layerIdName")
            if layer_id is not None and layer_id.text != layer_id_name:
                layer_id.text = layer_id_name
                changed = True
        if changed:
            tree.write(state_path, encoding="UTF-8", xml_declaration=True)
            repaired.append(state_path.name)

    return repaired


def _clean_simulation_dir(simulation_dir: Path, project_name: str) -> None:
    simulation_dir.mkdir(parents=True, exist_ok=True)
    for path in simulation_dir.glob(f"{project_name}*"):
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()


def _momentum_files(simulation_dir: Path, project_name: str) -> list[str]:
    return sorted(path.name for path in simulation_dir.glob(f"{project_name}*") if path.is_file())


def _ads_internal_momentum_dir(workspace_dir: Path, library_name: str, cell_name: str, layout_view: str, em_setup_view: str) -> Path:
    return workspace_dir / "simulation" / library_name / cell_name / layout_view / f"{em_setup_view}_MoM"


def _copy_internal_momentum_outputs(
    *,
    workspace_dir: Path,
    library_name: str,
    cell_name: str,
    layout_view: str,
    em_setup_view: str,
    simulation_dir: Path,
    project_name: str,
) -> list[str]:
    internal_dir = _ads_internal_momentum_dir(workspace_dir, library_name, cell_name, layout_view, em_setup_view)
    if not internal_dir.exists():
        return []
    simulation_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for source in sorted(internal_dir.glob(f"{project_name}*")):
        if not source.is_file():
            continue
        target = simulation_dir / source.name
        shutil.copy2(source, target)
        copied.append(source.name)
    internal_state = internal_dir / "emStateFile.xml"
    if internal_state.exists():
        shutil.copy2(internal_state, simulation_dir / "emStateFile.xml")
    internal_cfg = internal_dir / "momentum.cfg"
    if internal_cfg.exists():
        shutil.copy2(internal_cfg, simulation_dir / "momentum.cfg")
    return copied


def _write_momentum_writer_macro(
    *,
    macro_path: Path,
    workspace_dir: Path,
    library_name: str,
    cell_name: str,
    em_setup_view: str,
    simulation_dir: Path,
    status_path: Path,
) -> Path:
    macro = f"""defun nlrf_momentum_error_handler(code, class, op, line, col) {{
    decl status = fopen({_ael_string(status_path)}, "a");
    fputs(status, strcat("ERROR=", class, " code=", code, " line=", line, " col=", col, "\\n"));
    fclose(status);
    de_exit();
    return TRUE;
}};

decl previous_error_handler = on_error(nlrf_momentum_error_handler);
decl status = fopen({_ael_string(status_path)}, "w");
fputs(status, "START\\n");
fclose(status);

decl workspace_ok = de_open_workspace({_ael_string(workspace_dir)});
status = fopen({_ael_string(status_path)}, "a");
if (workspace_ok) {{
    fputs(status, "WORKSPACE_OPENED\\n");
}} else {{
    fputs(status, "ERROR=de_open_workspace failed\\n");
    fclose(status);
    de_exit();
}}
fclose(status);

if (!find_word("dex_em_writeSimulationFiles")) {{
    status = fopen({_ael_string(status_path)}, "a");
    fputs(status, "ERROR=dex_em_writeSimulationFiles is not defined in ADS Design Environment\\n");
    fclose(status);
    de_close_workspace_without_prompting();
    de_exit();
}}

decl design_context = db_find_design_context_from_name(
    {_ael_string(f"{library_name}:{cell_name}:layout")},
    READ_ONLY_DSN_MODE,
    TRUE
);
status = fopen({_ael_string(status_path)}, "a");
if (design_context) {{
    fputs(status, "DESIGN_CONTEXT_OPENED\\n");
}} else {{
    fputs(status, "ERROR=db_find_design_context_from_name failed\\n");
    fclose(status);
    de_close_workspace_without_prompting();
    de_exit();
}}
fclose(status);

decl linked_setup = deem_find_em_setup_view_name_for_context(design_context);
status = fopen({_ael_string(status_path)}, "a");
if (linked_setup) {{
    fprintf(status, "LINKED_EM_SETUP=%s\\n", linked_setup);
}} else {{
    fputs(status, "LINKED_EM_SETUP=NULL\\n");
}}
fclose(status);

status = fopen({_ael_string(status_path)}, "a");
fputs(status, "PREPROCESS_START\\n");
fclose(status);

deem_run_create_preprocessed_geometry(design_context, {_ael_string(em_setup_view)});

status = fopen({_ael_string(status_path)}, "a");
fputs(status, "PREPROCESS_DONE\\n");
fclose(status);

decl write_result = dex_em_writeSimulationFiles(
    {_ael_string(library_name)},
    {_ael_string(cell_name)},
    {_ael_string(em_setup_view)},
    {_ael_string(simulation_dir)}
);

status = fopen({_ael_string(status_path)}, "a");
fprintf(status, "RESULT=%s\\n", write_result);
fclose(status);

on_error(previous_error_handler);
de_close_workspace_without_prompting();
de_exit();
"""
    macro_path.write_text(macro, encoding="utf-8")
    return macro_path


def _terminate_process_tree(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, text=True, check=False)
    else:
        subprocess.run(["kill", "-TERM", str(pid)], capture_output=True, text=True, check=False)


def _run_ads_macro(
    install: ADSInstall,
    macro_path: Path,
    *,
    status_path: Path,
    simulation_dir: Path,
    project_name: str,
    timeout_s: int = DEFAULT_ADS_MACRO_TIMEOUT_S,
) -> str:
    """Launch ADS macro playback and wait for either status or proj.* output."""

    env = install.environment()
    status_path.unlink(missing_ok=True)
    command = [str(install.ads_exe), "-nw", "-m", _ads_path(macro_path)]
    stdout_path = simulation_dir / "write_momentum_inputs.stdout.txt"
    stderr_path = simulation_dir / "write_momentum_inputs.stderr.txt"
    stdout_handle = stdout_path.open("w", encoding="utf-8", errors="replace")
    stderr_handle = stderr_path.open("w", encoding="utf-8", errors="replace")
    try:
        try:
            process = subprocess.Popen(
                command,
                cwd=str(simulation_dir),
                env=env,
                stdout=stdout_handle,
                stderr=stderr_handle,
            )
        except OSError as exc:
            return (
                "ADS macro launch failed before ADS could start.\n"
                f"Command: {' '.join(command)}\n"
                f"Working directory: {simulation_dir}\n"
                f"Windows error: {exc}"
            )
    finally:
        stdout_handle.close()
        stderr_handle.close()
    deadline = time.monotonic() + timeout_s
    observed_files: list[str] = []
    try:
        while time.monotonic() < deadline:
            if status_path.exists():
                text = status_path.read_text(encoding="utf-8", errors="replace")
                if "RESULT=" in text or "ERROR=" in text:
                    return text.strip()
            observed_files = _momentum_files(simulation_dir, project_name)
            if all(name in observed_files for name in EXPECTED_MOMENTUM_INPUTS):
                return "ADS macro completed; expected Momentum files are present."
            if process.poll() is not None:
                break
            time.sleep(1.0)

    finally:
        if process.poll() is None:
            _terminate_process_tree(process.pid)

    if status_path.exists():
        status = status_path.read_text(encoding="utf-8", errors="replace").strip()
    else:
        status = "ADS macro status file was not written."
    details = [status]
    if observed_files:
        details.append(f"Observed files: {', '.join(observed_files)}")
    details.append(f"ADS macro timed out or exited before writing complete {project_name}.* Momentum inputs.")
    return "\n".join(details)


def write_momentum_inputs_from_job(
    job_json: Path,
    ads_root: Path | None = None,
    *,
    force_clean: bool = True,
    explicit_point_stimulus: bool = True,
    ads_macro_timeout_s: int = DEFAULT_ADS_MACRO_TIMEOUT_S,
) -> MomentumSetupResult:
    """Create the substrate/EM setup and ask ADS to write proj.* Momentum files."""

    job_json = Path(job_json).resolve()
    install = ADSInstall.detect(ads_root)
    install.apply_to_current_process()

    from keysight.ads import ael, de

    job = _load_job(job_json)
    workspace_dir = Path(job["workspace_dir"]).resolve()
    library_name = job["library"]
    library_dir = (workspace_dir / library_name).resolve()
    cell_name = job["cell"]
    layout_view = job.get("layout_view", "layout")
    em_setup_view = _em_setup_view_name(job)
    project_name = job.get("project_name", "proj")
    simulation_dir = Path(job.get("simulation_dir", job_json.parent / "ads_simulation")).resolve()
    substrate_name = _substrate_ads_name(job)
    substrate_ref = f"{library_name}:{substrate_name}"

    if not de.directory_might_be_workspace(workspace_dir):
        raise FileNotFoundError(f"ADS workspace does not exist yet: {workspace_dir}")
    if not library_dir.exists():
        raise FileNotFoundError(f"ADS library does not exist yet: {library_dir}")

    if force_clean:
        _clean_simulation_dir(simulation_dir, project_name)
    else:
        simulation_dir.mkdir(parents=True, exist_ok=True)

    writer_macro_path = simulation_dir / "write_momentum_inputs.ael"
    writer_status_path = simulation_dir / "write_momentum_inputs.status"

    workspace = de.Workspace(workspace_dir)
    workspace.open(force=True)
    ael_result = None
    try:
        if library_name not in workspace.library_names:
            workspace.add_library(library_name, library_dir, de.LibraryMode.NON_SHARED)
        library = de.Library.get(library_name)
        if not library.has_tech and not library.has_attached_tech:
            library.create_layout_tech_std_ads("millimeter", 1000)

        _write_materials_database(library_dir, job.get("substrate", {}))
        _write_ro4003c_substrate(library_dir, substrate_name, job.get("substrate", {}))
        ael.call.db_set_lib_em_substrate_name(library_name, substrate_ref)
        _write_em_setup_view(
            workspace_dir=workspace_dir,
            library_dir=library_dir,
            library_name=library_name,
            cell_name=cell_name,
            layout_view=layout_view,
            em_setup_view=em_setup_view,
            substrate_ref=substrate_ref,
            simulation_dir=simulation_dir,
            frequency_plan=job["frequency_plan"],
            ports=job["geometry"]["port_locations"],
            dataset_name=job["design_id"],
        )

        _write_momentum_writer_macro(
            macro_path=writer_macro_path,
            workspace_dir=workspace_dir,
            library_name=library_name,
            cell_name=cell_name,
            em_setup_view=em_setup_view,
            simulation_dir=simulation_dir,
            status_path=writer_status_path,
        )
    finally:
        if de.workspace_is_open():
            de.close_workspace()

    ael_result = _run_ads_macro(
        install,
        writer_macro_path,
        status_path=writer_status_path,
        simulation_dir=simulation_dir,
        project_name=project_name,
        timeout_s=ads_macro_timeout_s,
    )
    internal_dir = _ads_internal_momentum_dir(workspace_dir, library_name, cell_name, layout_view, em_setup_view)
    repaired_port_files = _repair_momentum_port_layers(internal_dir, project_name)
    copied_files = _copy_internal_momentum_outputs(
        workspace_dir=workspace_dir,
        library_name=library_name,
        cell_name=cell_name,
        layout_view=layout_view,
        em_setup_view=em_setup_view,
        simulation_dir=simulation_dir,
        project_name=project_name,
    )
    if copied_files:
        ael_result = f"{ael_result}\nCopied ADS internal Momentum files: {', '.join(copied_files)}"

    repaired_port_files = sorted(set(repaired_port_files + _repair_momentum_port_layers(simulation_dir, project_name)))
    if repaired_port_files:
        ael_result = f"{ael_result}\nRepaired Momentum port layers: {', '.join(repaired_port_files)}"

    if explicit_point_stimulus:
        stim_path = simulation_dir / f"{project_name}.sti"
        if stim_path.exists():
            _write_explicit_point_stimulus(stim_path, job["frequency_plan"])

    files = _momentum_files(simulation_dir, project_name)
    missing = [name for name in EXPECTED_MOMENTUM_INPUTS if name not in files]
    result = MomentumSetupResult(
        status="momentum_inputs_created" if not missing else "momentum_inputs_incomplete",
        workspace_dir=str(workspace_dir),
        library=library_name,
        cell=cell_name,
        layout_view=layout_view,
        em_setup_view=em_setup_view,
        substrate_name=substrate_name,
        simulation_dir=str(simulation_dir),
        project_name=project_name,
        files_written=files,
        missing_files=missing,
        ael_result=None if ael_result is None else str(ael_result),
    )
    status_path = job_json.parent / "ads_momentum_setup_status.json"
    status_path.write_text(json.dumps(result.as_dict(), indent=2) + "\n", encoding="utf-8")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create ADS Momentum substrate/EM setup files and write proj.* inputs.")
    parser.add_argument("job_json", type=Path)
    parser.add_argument("--ads-root", type=Path, default=None)
    parser.add_argument("--no-clean", action="store_true", help="Do not remove existing proj* files first.")
    parser.add_argument(
        "--ads-macro-timeout-s",
        type=int,
        default=DEFAULT_ADS_MACRO_TIMEOUT_S,
        help="Seconds to wait for ADS -nw -m macro playback to write proj.* files.",
    )
    parser.add_argument(
        "--adaptive-stimulus",
        action="store_true",
        help="Keep ADS' adaptive stimulus plan instead of replacing proj.sti with explicit points.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = write_momentum_inputs_from_job(
        args.job_json,
        ads_root=args.ads_root,
        force_clean=not args.no_clean,
        explicit_point_stimulus=not args.adaptive_stimulus,
        ads_macro_timeout_s=args.ads_macro_timeout_s,
    )
    print(json.dumps(result.as_dict(), indent=2))
    return 0 if result.ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
