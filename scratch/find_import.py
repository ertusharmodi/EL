import os
import re

for root, _, files in os.walk('.'):
    if '.venv' in root or '.git' in root: continue
    for f in files:
        if f.endswith('.py'):
            p = os.path.join(root, f)
            with open(p, 'r') as file:
                lines = file.readlines()
                for i, line in enumerate(lines):
                    if 'extractor' in line:
                        print(f"{p}:{i+1}:{line.strip()}")
