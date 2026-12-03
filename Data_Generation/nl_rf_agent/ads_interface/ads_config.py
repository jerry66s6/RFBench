from __future__ import annotations

import argparse
import json
import os
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path


DEFAULT_ADS_CANDIDATES = (
    Path(r"C:\Program Files\Keysight\ADS2025_Update1"),
    Path(r"D:\Program Files\Keysight\ADS2025_Update1"),
    Path(r"C:\Program Files\Keysight\ADS2024_Update1"),
    Path(r"D:\Program Files\Keysight\ADS2024_Update1"),
)


def _path_key(path: str) -> str:
    return os.path.normcase(os.path.normpath(path.strip().strip('"')))


def _dedupe_path_entries(entries: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for entry in entries:
        if not entry:
            continue
        key = _path_key(entry)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(entry)
    return deduped


@dataclass(frozen=True)
class ADSInstall:
    root: Path
    ads_exe: Path
    momentum_wrapper: Path
    python_exe: Path

    @classmethod
    def detect(cls, preferred_root: str | os.PathLike | None = None) -> "ADSInstall":
        candidates: list[Path] = []
        if preferred_root:
            candidates.append(Path(preferred_root))
        if os.environ.get("HPEESOF_DIR"):
            candidates.append(Path(os.environ["HPEESOF_DIR"]))
        candidates.extend(DEFAULT_ADS_CANDIDATES)

        for root in candidates:
            install = cls(
                root=root,
                ads_exe=root / "bin" / "ads.exe",
                momentum_wrapper=root / "bin" / "adsMomWrapper.bat",
                python_exe=root / "tools" / "python" / "python.exe",
            )
            if install.ads_exe.exists() and install.momentum_wrapper.exists() and install.python_exe.exists():
                return install
        searched = ", ".join(str(p) for p in candidates)
        raise FileNotFoundError(f"Could not detect a usable ADS install. Searched: {searched}")

    def environment(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = os.environ.copy()
        env["HPEESOF_DIR"] = str(self.root)
        env["COMPL_DIR"] = str(self.root)
        env["DEINVOKE_NO_SPLASH"] = "1"
        env["ADS_NO_BACKGROUND"] = "on"
        env["SIMARCH"] = "win32_64" if os.name == "nt" else "linux_x86_64"
        path_entries = [
            self.root / "bin",
            self.root / "tools" / "python",
            self.root / "adsptolemy" / f"lib.{env['SIMARCH']}",
        ]
        existing_path = env.get("PATH", "")
        entries = [str(path) for path in path_entries] + existing_path.split(os.pathsep)
        env["PATH"] = os.pathsep.join(_dedupe_path_entries(entries))
        env.setdefault("LOCALAPPDATA", str(Path(r"C:\tmp")))
        env.setdefault("HOME", env.get("USERPROFILE", str(Path.home())))
        if extra:
            env.update(extra)
        return env

    def apply_to_current_process(self, extra: dict[str, str] | None = None) -> None:
        """Apply ADS variables to this Python process without inflating PATH.

        ADS Python API imports need these variables in ``os.environ``. Updating
        the full environment repeatedly can keep prepending ADS paths during
        long batches, eventually tripping Windows' 32767-character variable
        limit. This method updates only the ADS-relevant variables and keeps
        PATH de-duplicated.
        """

        env = self.environment(extra)
        keys = {
            "HPEESOF_DIR",
            "COMPL_DIR",
            "DEINVOKE_NO_SPLASH",
            "ADS_NO_BACKGROUND",
            "SIMARCH",
            "PATH",
            "LOCALAPPDATA",
            "HOME",
        }
        if extra:
            keys.update(extra)
        for key in keys:
            if key in env:
                os.environ[key] = env[key]

    def as_dict(self) -> dict[str, str]:
        return {key: str(value) for key, value in asdict(self).items()}


def verify_momentum(install: ADSInstall, timeout_s: int = 30) -> dict[str, object]:
    result = subprocess.run(
        [str(install.momentum_wrapper), "--version"],
        cwd=str(install.root),
        env=install.environment(),
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    return {
        "returncode": result.returncode,
        "stdout": result.stdout.strip(),
        "stderr": result.stderr.strip(),
        "ok": result.returncode == 0,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Detect ADS and verify Momentum CLI access.")
    parser.add_argument("--ads-root", type=Path, default=None)
    parser.add_argument("--verify", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    install = ADSInstall.detect(args.ads_root)
    payload: dict[str, object] = {"install": install.as_dict()}
    if args.verify:
        payload["momentum"] = verify_momentum(install)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
