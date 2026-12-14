"""FastAPI backend for the CV final-project demo app.

Importing the package puts the project root on ``sys.path`` so the project
modules (``detector``, ``pca_recognizer``) can be imported by the services.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
