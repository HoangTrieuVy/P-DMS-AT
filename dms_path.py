"""Locate and import the DMS solver library (``python_dms/lib/tools_dms.py``).

The solver library is not tracked in this repository. Set the ``DMS_LIB``
environment variable to the folder that holds ``tools_dms.py``, or place it at
``<repo>/python_dms/lib/``.
"""
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_LIB = REPO_ROOT / "python_dms" / "lib"


def load_tools_dms():
    """Return the ``tools_dms`` module, or exit with a clear message."""
    lib = Path(os.environ.get("DMS_LIB", DEFAULT_LIB)).resolve()
    if str(lib) not in sys.path:
        sys.path.insert(0, str(lib))
    try:
        import tools_dms
    except ImportError as exc:
        sys.exit(
            f"Cannot import 'tools_dms' from {lib} ({exc}).\n"
            "The DMS solver library is not included in this repository: put "
            "tools_dms.py in python_dms/lib/ or set DMS_LIB to its folder."
        )
    return tools_dms
