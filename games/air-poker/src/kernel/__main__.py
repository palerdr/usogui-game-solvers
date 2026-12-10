"""Run one kernel script: ``python -B -m src.kernel dp|exact|sampler [args]``."""

import sys

from . import dp, exact, sampler

COMMANDS = {"dp": dp.main, "exact": exact.main, "sampler": sampler.main}

if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
    sys.exit(f"usage: python -B -m src.kernel {{{','.join(COMMANDS)}}} [args]")
COMMANDS[sys.argv.pop(1)]()
