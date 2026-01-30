#!/bin/bash
cd "$(dirname "$0")"
source venv/bin/activate
python3 wordle_gpt_solver.py
