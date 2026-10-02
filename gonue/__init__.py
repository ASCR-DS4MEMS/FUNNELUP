import os
import platform

GONUE_DIR = os.path.dirname(os.path.realpath(__file__))

# On macOS, torch and the CVODE solver (scikit-sundae) each ship an OpenMP
# runtime; loading both in one process aborts with "OMP: Error #15" unless
# duplicates are allowed. Set when gonue is imported, before the CVODE
# solver is.
if platform.system() == "Darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from gonue.logging_config import setup_logging

logger = setup_logging(level="INFO")
