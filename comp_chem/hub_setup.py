"""hub_setup: make sure the packages the computational labs need are installed.

Called once near the top of every part:

    from hub_setup import ensure_packages
    ensure_packages()

If PySCF (or another package below) is missing or too old, it is installed with pip into the
student's own folder (``pip install --user``), which on a JupyterHub is kept between sessions,
so the install happens only the first time. If a --user install is not possible (for example
inside a virtual environment), it falls back to a normal install.

To change the version used by every part, edit REQUIRED below.
"""
import importlib
import importlib.util
import site
import subprocess
import sys

try:
    from importlib.metadata import version as _version, PackageNotFoundError
except ImportError:  # Python < 3.8
    _version, PackageNotFoundError = None, Exception

# import name -> (pip requirement to install, minimum acceptable version or None)
REQUIRED = {
    "pyscf":   ("pyscf==2.15.1", "2.4"),     # the version the parts were tested with
    "sklearn": ("scikit-learn>=1.3", "1.3"),
    "py3Dmol": ("py3Dmol>=2.0", None),
}
# if the pinned version cannot be installed (e.g. no wheel for this Python), try this instead
FALLBACK = {"pyscf": "pyscf>=2.4"}

_DIST = {"sklearn": "scikit-learn"}          # import name -> distribution name, where they differ


def _vtuple(v):
    out = []
    for part in v.split(".")[:3]:
        digits = "".join(ch for ch in part if ch.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


def _installed_version(module):
    if importlib.util.find_spec(module) is None:
        return None
    if _version is None:
        return "?"
    try:
        return _version(_DIST.get(module, module))
    except PackageNotFoundError:
        return "?"


def _needs_install(module, minimum):
    v = _installed_version(module)
    if v is None:
        return True
    return bool(minimum) and v != "?" and _vtuple(v) < _vtuple(minimum)


def _pip(requirements, user):
    cmd = [sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "--upgrade"]
    if user:
        cmd.append("--user")
    proc = subprocess.run(cmd + list(requirements), capture_output=True, text=True)
    return proc.returncode == 0, (proc.stderr or proc.stdout).strip()


def _refresh_paths():
    """Make packages installed during this session importable without a kernel restart."""
    try:
        user_site = site.getusersitepackages()
        if user_site not in sys.path:
            site.addsitedir(user_site)
    except Exception:
        pass
    importlib.invalidate_caches()


def ensure_packages(required=None, verbose=True):
    """Install any missing package in ``required`` (default REQUIRED). Returns True if all are available."""
    required = REQUIRED if required is None else required
    todo = [m for m, (_, minimum) in required.items() if _needs_install(m, minimum)]
    if not todo:
        if verbose:
            print("✅ Software check: " + ", ".join(f"{m} {_installed_version(m)}" for m in required))
        return True

    reqs = [required[m][0] for m in todo]
    if verbose:
        print(f"📦 Installing {', '.join(reqs)} (first time only, about 1–2 minutes) ...", flush=True)
    ok, msg = _pip(reqs, user=True)
    if not ok:                                   # e.g. --user not allowed in a virtual environment
        ok, msg = _pip(reqs, user=False)
    if not ok and any(m in FALLBACK for m in todo):
        reqs = [FALLBACK.get(m, required[m][0]) for m in todo]
        ok, msg = _pip(reqs, user=True)
        if not ok:
            ok, msg = _pip(reqs, user=False)
    _refresh_paths()

    still = [m for m in todo if importlib.util.find_spec(m) is None]
    if still:
        print("❌ Could not install: " + ", ".join(still) + ". Ask your instructor; the pip message was:\n" + msg[-1500:])
        return False
    # a module imported earlier in this kernel at an old version stays loaded until a restart
    stale = [m for m in todo if m in sys.modules]
    if verbose:
        print("✅ Installed: " + ", ".join(f"{m} {_installed_version(m)}" for m in todo))
        if stale:
            print("⚠️  Restart the kernel (Kernel → Restart) and run the notebook again from the top, "
                  "so the new version is used.")
    return True


if __name__ == "__main__":
    sys.exit(0 if ensure_packages() else 1)
