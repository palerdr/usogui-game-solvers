"""Run one solver script: ``python -B -m src.solver robust|allocate [args]``."""

import sys

from . import allocate, robust

COMMANDS = {"robust": robust.main, "allocate": allocate.main}

if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
    sys.exit(f"usage: python -B -m src.solver {{{','.join(COMMANDS)}}} [args]")
COMMANDS[sys.argv.pop(1)]()
