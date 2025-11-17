import os

GONUE_DIR = os.path.dirname(os.path.realpath(__file__))

from gonue.logging_config import setup_logging

logger = setup_logging(level="INFO")
