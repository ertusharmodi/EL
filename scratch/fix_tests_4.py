import re
import os

# fix test_memory.py
p = 'tests/test_memory.py'
if os.path.exists(p):
    with open(p, 'r') as f: c = f.read()
    c = re.sub(r'^\s*import\s+memory\.short_term\s+as\s+memory_retriever', 'import memory.short_term as memory_retriever', c, flags=re.MULTILINE)
    with open(p, 'w') as f: f.write(c)

# fix llm/fast_path.py
p = 'llm/fast_path.py'
if os.path.exists(p):
    with open(p, 'r') as f: c = f.read()
    c = re.sub(r'import\s+memory\.profile\s+as\s+memory\.manager\s+as\s+memory_manager', 'import memory.manager as memory_manager', c)
    c = re.sub(r'import\s+memory\.profile\s+as\s+memory', 'import memory.profile as memory', c)
    with open(p, 'w') as f: f.write(c)
    
# check if audio.py or audio.pyc exist and remove
if os.path.exists('audio.py'):
    os.remove('audio.py')
if os.path.exists('audio.pyc'):
    os.remove('audio.pyc')
for root, dirs, files in os.walk('__pycache__'):
    for file in files:
        if file.startswith('audio'):
            os.remove(os.path.join(root, file))

# fix audio package
if not os.path.exists('audio/__init__.py'):
    with open('audio/__init__.py', 'w') as f: f.write('')

