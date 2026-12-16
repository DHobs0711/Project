"""Keeps the Visual Studio project file in step with the code."""

import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NS = {"ms": "http://schemas.microsoft.com/developer/msbuild/2003"}


def project():
    return ET.parse(ROOT / "DeepfakeChecker.pyproj").getroot()


def listed(kind):
    return {item.get("Include").replace("\\", "/")
            for item in project().iterfind(f"ms:ItemGroup/ms:{kind}", NS)}


def test_startup_file_is_the_window():
    startup = project().find("ms:PropertyGroup/ms:StartupFile", NS).text
    assert startup == "app.py"
    assert (ROOT / startup).exists()


def test_every_python_file_is_in_the_project():
    on_disk = {str(p.relative_to(ROOT)).replace("\\", "/")
               for folder in ("deepfake_checker", "training", "tests")
               for p in (ROOT / folder).glob("*.py")}
    on_disk |= {p.name for p in ROOT.glob("*.py")}   # check.py, app.py
    assert on_disk == listed("Compile")


def test_every_listed_file_exists():
    for path in listed("Compile") | listed("Content"):
        assert (ROOT / path).exists(), f"{path} is in the project but missing"


def test_solution_points_at_the_project():
    solution = (ROOT / "DeepfakeChecker.sln").read_text(encoding="utf-8-sig")
    assert '"DeepfakeChecker.pyproj"' in solution
