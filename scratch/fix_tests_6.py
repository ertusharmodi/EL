import os
import re

# fix memory/extractor.py
with open('memory/extractor.py', 'r') as f: c = f.read()
c = re.sub(r'import\s+memory\.profile\s+as\s+memory\.manager\s+as\s+memory_manager', 'import memory.manager as memory_manager', c)
with open('memory/extractor.py', 'w') as f: f.write(c)

# fix memory/manager.py
with open('memory/manager.py', 'r') as f: c = f.read()
c = re.sub(r'^\s*import\s+memory\.short_term\s+as\s+memory_retriever', '    import memory.short_term as memory_retriever', c, flags=re.MULTILINE)
with open('memory/manager.py', 'w') as f: f.write(c)

