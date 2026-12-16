import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Do not try to reach MLflow when importing app.py in unit tests.
os.environ.setdefault("AB_SKIP_PRELOAD", "1")
