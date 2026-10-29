#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Early-exit CLI 薄壳：calibrate / show / evaluate / infer / export。

用法：
    python scripts/early_exit.py calibrate --help
    python scripts/early_exit.py calibrate --exp-dir <exp> --epsilon 0.5 \
        --family auto --out exports/<name>
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from early_exit.cli import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
