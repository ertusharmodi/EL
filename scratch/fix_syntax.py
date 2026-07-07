import os
import re

for root, _, files in os.walk('.'):
    if '.venv' in root or '.git' in root or 'scratch' in root or '.pytest_cache' in root:
        continue
    for file in files:
        if file.endswith('.py'):
            path = os.path.join(root, file)
            with open(path, 'r') as f: c = f.read()
            new_c = re.sub(r'import\s+memory\.profile\s+as\s+([\w\.]+)\s+as\s+([\w\.]+)', r'import \1 as \2', c)
            new_c = re.sub(r'import\s+conversation\.history\s+as\s+([\w\.]+)\s+as\s+([\w\.]+)', r'import \1 as \2', new_c)
            if new_c != c:
                with open(path, 'w') as f:
                    f.write(new_c)
                print(f"Fixed {path}")
