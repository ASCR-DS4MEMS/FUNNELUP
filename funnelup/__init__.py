import os
import platform

FUNNELUP_DIR = os.path.dirname(os.path.realpath(__file__))

# On macOS, torch and the CVODE solver (scikit-sundae) each ship an OpenMP
# runtime; loading both in one process aborts with "OMP: Error #15" unless
# duplicates are allowed. Set when funnelup is imported, before the CVODE
# solver is.
if platform.system() == "Darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from funnelup.logging_config import setup_logging

logger = setup_logging(level="INFO")
