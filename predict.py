#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convenience wrapper for prediction
Redirects to scripts/prediction/predict_single_card.py
"""
import sys
import os
import subprocess

if __name__ == "__main__":
    script_path = os.path.join(os.path.dirname(__file__), 'scripts', 'prediction', 'predict_single_card.py')
    subprocess.run([sys.executable, script_path] + sys.argv[1:])
