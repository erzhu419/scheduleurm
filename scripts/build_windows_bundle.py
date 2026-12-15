"""Build the portable Scheduleurm Windows x64 ZIP bundle from a built wheel."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

DEFAULT_PYTHON_VERSION = "3.14.10"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Scheduleurm-Bundle-Builder/0.2"})
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out)


def _python_xy(version: str) -> str:
    parts = version.split(".")
    return f"{parts[0]}.{parts[1]}"


def _python_tag(version: str) -> str:
    parts = version.split(".")
    return f"python{parts[0]}{parts[1]}"


def _extract_embed_python(embed_zip: Path, runtime_dir: Path, python_version: str) -> None:
    runtime_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(embed_zip) as zf:
        zf.extractall(runtime_dir)
    pth_name = f"{_python_tag(python_version)}._pth"
    pth_path = runtime_dir / pth_name
    if not pth_path.is_file():
        raise RuntimeError(f"Expected {pth_name} inside {embed_zip}")
    lines = [
        f"{_python_tag(python_version)}.zip",
        ".",
        "Lib/site-packages",
        "import site",
    ]
    pth_path.write_text("\n".join(lines) + "\n", encoding="ascii")
    (runtime_dir / "Lib" / "site-packages").mkdir(parents=True, exist_ok=True)


def _install_dependencies(wheel: Path, site_packages: Path, python_version: str) -> None:
    py_xy = _python_xy(python_version)
    # Install binary/runtime dependencies targeting Windows x64 cp<XY> without
    # requiring the build host to run the exact same Python minor version.
    deps = ["mcp>=1.27.1,<2", "textual>=8,<9", "pywin32>=306"]
    cmd = [
        sys.executable, "-m", "pip", "install",
        "--no-warn-script-location",
        "--disable-pip-version-check",
        "--target", str(site_packages),
        "--platform", "win_amd64",
        "--implementation", "cp",
        "--python-version", py_xy,
        "--only-binary=:all:",
        "--upgrade",
        *deps,
    ]
    subprocess.run(cmd, check=True)
    # Install the pure-Python scheduleurm wheel itself without re-resolving extras.
    subprocess.run(
        [
            sys.executable, "-m", "pip", "install",
            "--no-warn-script-location",
            "--disable-pip-version-check",
            "--no-deps",
            "--target", str(site_packages),
            str(wheel),
        ],
        check=True,
    )
    # Remove __pycache__ and .pyc/.pyo files to keep the portable archive clean and reproducible.
    for cache_dir in list(site_packages.rglob("__pycache__")):
        shutil.rmtree(cache_dir, ignore_errors=True)
    for pyc in list(site_packages.rglob("*.pyc")) + list(site_packages.rglob("*.pyo")):
        pyc.unlink(missing_ok=True)
    # Remove console script shims generated under site-packages/bin (bundle uses run.py + *.cmd).
    bin_dir = site_packages / "bin"
    if bin_dir.is_dir():
        shutil.rmtree(bin_dir, ignore_errors=True)


def _wheel_version(wheel: Path) -> str:
    with zipfile.ZipFile(wheel) as zf:
        for name in zf.namelist():
            if name.endswith(".dist-info/METADATA"):
                for line in zf.read(name).decode("utf-8").splitlines():
                    if line.startswith("Version:"):
                        return line.split(":", 1)[1].strip()
    raise RuntimeError(f"Could not determine package version from {wheel}")


def _copy_template_text(src: Path, dst: Path, *, replacements: dict[str, str] | None = None, crlf: bool = False) -> None:
    text = src.read_text(encoding="utf-8").replace("\r\n", "\n")
    if replacements:
        for k, v in replacements.items():
            text = text.replace(k, v)
    if crlf:
        text = text.replace("\n", "\r\n")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(text.encode("utf-8"))


def build_bundle(
    *,
    repo_root: Path,
    wheel: Path,
    output_dir: Path,
    python_version: str = DEFAULT_PYTHON_VERSION,
    embed_zip: Path | None = None,
) -> Path:
    version = _wheel_version(wheel)
    templates = repo_root / "packaging" / "windows"
    if not templates.is_dir():
        raise FileNotFoundError(f"Missing Windows packaging templates: {templates}")

    output_dir.mkdir(parents=True, exist_ok=True)
    out_zip = output_dir / f"Scheduleurm-{version}-Windows-x64.zip"

    with tempfile.TemporaryDirectory(prefix="scheduleurm-win-build-") as tmp:
        tmp_path = Path(tmp)
        stage = tmp_path / "bundle"
        app_dir = stage / "app"
        runtime_dir = app_dir / "runtime"

        if embed_zip is None:
            embed_url = f"https://www.python.org/ftp/python/{python_version}/python-{python_version}-embed-amd64.zip"
            embed_zip = tmp_path / f"python-{python_version}-embed-amd64.zip"
            print(f"Downloading {embed_url} ...")
            _download(embed_url, embed_zip)
        else:
            embed_zip = Path(embed_zip).resolve()

        print(f"Extracting embedded Python {python_version} into runtime/ ...")
        _extract_embed_python(embed_zip, runtime_dir, python_version)

        print(f"Installing dependencies and {wheel.name} ...")
        _install_dependencies(wheel, runtime_dir / "Lib" / "site-packages", python_version)

        replacements = {
            "@VERSION@": version,
            "@PYTHON_VERSION@": python_version,
        }
        _copy_template_text(templates / "install.cmd", stage / "install.cmd", crlf=True)
        _copy_template_text(templates / "install.ps1", stage / "install.ps1", crlf=True)
        _copy_template_text(templates / "README.md", stage / "README.md", replacements=replacements, crlf=True)
        _copy_template_text(templates / "app" / "open-tui.cmd", app_dir / "open-tui.cmd", crlf=True)
        _copy_template_text(templates / "app" / "codex-route.cmd", app_dir / "codex-route.cmd", crlf=True)
        _copy_template_text(templates / "app" / "codex-login.cmd", app_dir / "codex-login.cmd", crlf=True)
        _copy_template_text(templates / "app" / "scheduleurm.cmd", app_dir / "scheduleurm.cmd", crlf=True)
        _copy_template_text(templates / "app" / "start-watcher.cmd", app_dir / "start-watcher.cmd", crlf=True)
        _copy_template_text(templates / "app" / "run.py", app_dir / "run.py", crlf=False)
        _copy_template_text(templates / "app" / "nodes.example.json", app_dir / "nodes.example.json", crlf=False)
        shutil.copy2(repo_root / "LICENSE", app_dir / "LICENSE-Scheduleurm.txt")

        print(f"Packing {out_zip} ...")
        if out_zip.exists():
            out_zip.unlink()
        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for item in sorted(stage.rglob("*")):
                arcname = item.relative_to(stage).as_posix()
                if item.is_dir():
                    zf.writestr(arcname + "/", b"")
                else:
                    zf.write(item, arcname)

    print(f"Built Windows bundle: {out_zip} ({out_zip.stat().st_size / (1024 * 1024):.1f} MB)")
    return out_zip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True, help="Path to built scheduleurm-*.whl")
    parser.add_argument("--output-dir", type=Path, default=Path("dist-win"), help="Directory for output ZIP")
    parser.add_argument("--python-version", default=DEFAULT_PYTHON_VERSION, help="Embedded Python x64 version")
    parser.add_argument("--embed-zip", type=Path, default=None, help="Optional pre-downloaded Python embeddable ZIP")
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    build_bundle(
        repo_root=repo_root,
        wheel=args.wheel.resolve(),
        output_dir=args.output_dir.resolve(),
        python_version=args.python_version,
        embed_zip=args.embed_zip,
    )


if __name__ == "__main__":
    main()
