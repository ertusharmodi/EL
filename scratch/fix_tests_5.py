import re
import os

# fix memory/extractor.py
p = 'memory/extractor.py'
if os.path.exists(p):
    with open(p, 'r') as f: c = f.read()
    c = re.sub(r'import\s+memory\.profile\s+as\s+memory\.extractor\s+as\s+llm_extractor', 'import memory.extractor as llm_extractor', c)
    c = re.sub(r'import\s+memory\.profile\s+as\s+memory\.extractor\s+as\s+regex_extractor', 'import memory.extractor as regex_extractor', c)
    with open(p, 'w') as f: f.write(c)

# fix memory/manager.py
p = 'memory/manager.py'
if os.path.exists(p):
    with open(p, 'r') as f: c = f.read()
    c = re.sub(r'^\s*import\s+memory\.profile\s+as\s+memory\.short_term\s+as\s+memory_retriever', '    import memory.short_term as memory_retriever', c, flags=re.MULTILINE)
    c = re.sub(r'import\s+memory\.profile\s+as\s+memory\.long_term\s+as\s+retriever', 'import memory.long_term as retriever', c)
    with open(p, 'w') as f: f.write(c)
