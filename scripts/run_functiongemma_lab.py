#!/usr/bin/env python3
"""Launch the local FunctionGemma Lab using the existing Python environment."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from project01.functiongemma_lab import main
if __name__=="__main__":raise SystemExit(main())
