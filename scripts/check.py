"""Run ClimateApp checks against an isolated copy of the working sources."""

import argparse
import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NETWORK_EVENTS = {"socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr",
                  "socket.connect", "socket.sendto"}
LOOPBACK = {None, "localhost", "127.0.0.1", "::1"}


def run(*command):
    print("+", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, check=True)


def check_runtime():
    expected = (ROOT / ".python-version").read_text(encoding="utf-8").strip()
    if platform.python_implementation() != "CPython" or platform.python_version() != expected:
        raise RuntimeError(f"Se requiere CPython {expected}; encontrado {platform.python_version()}.")
    if Path(sys.prefix).resolve() != (ROOT / ".venv").resolve() or sys.prefix == sys.base_prefix:
        raise RuntimeError("Ejecuta el check con el Python de la .venv de este checkout.")
    print(f"CPython {expected} · {sys.executable}", flush=True)


def check_dependencies():
    system = {"Windows": "win", "Linux": "linux"}.get(platform.system())
    if not system or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise RuntimeError("Solo hay locks para Windows y Linux x64.")
    lock = ROOT / f"requirements-checks-{system}-x64.lock"
    pins = {line.split()[0] for line in lock.read_text().splitlines() if line and line[0].isalnum()}
    missing = set((ROOT / "requirements.txt").read_text().splitlines()) - pins
    if missing:
        raise RuntimeError(f"Lock desactualizado: {sorted(missing)}")
    for pin in sorted(pins):
        name, version = pin.split("==")
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = "ausente"
        if actual != version:
            raise RuntimeError(f"Se requiere {pin}, encontrado {actual}.")


def check_node_runtime():
    expected = (ROOT / ".node-version").read_text(encoding="utf-8").strip()
    actual = subprocess.check_output(["node", "--version"], text=True).strip()
    if actual != f"v{expected}":
        raise RuntimeError(f"Se requiere Node.js {expected}; encontrado {actual}.")
    print(f"Node.js {actual}", flush=True)


def run_node_fixtures():
    # The VM harnesses read only the component source and fake every network call.
    # Run from the checkout so Node never resolves entry points under AppData.
    tests = sorted(str(path) for path in Path("tests").glob("*.test.cjs"))
    if not tests:
        raise RuntimeError("No hay pruebas Node para Full.")
    run("node", "--test", *tests)


def copy_test_sources(destination):
    entries = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--",
         "app.py", "climate_app", "tests", ".streamlit/config.toml", "data/wind_thresholds.json"],
        cwd=ROOT, encoding="utf-8",
    )
    for name in set(entries.split("\0")) - {""}:
        source = ROOT / name
        if source.is_file() and source.resolve().is_relative_to(ROOT):
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)


def only_loopback(event, arguments):
    if event not in NETWORK_EVENTS:
        return
    address = arguments[-1] if event in {"socket.connect", "socket.sendto"} else arguments[0]
    host = address[0] if isinstance(address, tuple) else address
    if host not in LOOPBACK:
        raise PermissionError("Los checks de ClimateApp solo permiten conexiones Python a loopback.")


def run_fixtures(directory, pattern, full):
    for name in list(os.environ):
        if name.startswith(("CLIMATE_", "WEATHERNEXT_", "GOOGLE_", "CLOUDSDK_", "STREAMLIT_")):
            os.environ.pop(name)
    os.environ.update(
        CLIMATE_FORECAST_DB=str(directory / "forecasts.sqlite3"),
        GOOGLE_APPLICATION_CREDENTIALS=str(directory / "no-credentials.json"),
        STREAMLIT_BROWSER_GATHER_USAGE_STATS="false",
    )
    sys.path.insert(0, str(directory))
    sys.addaudithook(only_loopback)

    os.chdir(directory)
    try:
        if full:
            run(sys.executable, "-m", "compileall", "-q", "app.py", "climate_app")
        suite = unittest.defaultTestLoader.discover("tests", pattern=pattern)
        if not suite.countTestCases():
            raise RuntimeError(f"No hay pruebas para {pattern!r}.")
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
            return 1
        return 0
    finally:
        os.chdir(ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("Fast", "Full"), required=True)
    parser.add_argument("--pattern", help="Patrón de unittest para Fast, p. ej. test_automatic_location.py")
    args = parser.parse_args()
    full = args.mode == "Full"
    if full and args.pattern:
        parser.error("--pattern solo está disponible con Fast")
    pattern = "test_*.py" if full else args.pattern or "test_forecast.py"

    try:
        check_runtime()
        check_dependencies()
        if full:
            check_node_runtime()
        os.chdir(ROOT)
        run("git", "diff", "--check", "HEAD")
        run(sys.executable, "-m", "pip", "check")
        with tempfile.TemporaryDirectory(prefix="climateapp-checks-") as temp:
            directory = Path(temp)
            copy_test_sources(directory)
            result = run_fixtures(directory, pattern, full)
        if full and result == 0:
            run_node_fixtures()
        return result
    except subprocess.CalledProcessError as error:
        return error.returncode or 1
    except (OSError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
