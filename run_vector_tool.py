import multiprocessing
from pathlib import Path
import sys


if __name__ == "__main__":
    multiprocessing.freeze_support()

SOURCE = Path(__file__).resolve().parent / "src"
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

from vector_rule_tool.cli import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
