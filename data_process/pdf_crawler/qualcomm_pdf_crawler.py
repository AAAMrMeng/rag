#!/usr/bin/env python3
"""Backward-compatible script entry point for the structured PDF crawler."""

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "pdf_crawler"

from .browser import *  # noqa: F401,F403,E402
from .config import *  # noqa: F401,F403,E402
from .downloads import *  # noqa: F401,F403,E402
from .models import *  # noqa: F401,F403,E402
from .navigation import *  # noqa: F401,F403,E402
from .session import *  # noqa: F401,F403,E402
from .storage import *  # noqa: F401,F403,E402
from .workflow import *  # noqa: F401,F403,E402


if __name__ == "__main__":
    raise SystemExit(main())
