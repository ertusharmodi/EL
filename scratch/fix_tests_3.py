import re
import os

# fix test_conversation.py
p = 'tests/test_conversation.py'
if os.path.exists(p):
    with open(p, 'r') as f: c = f.read()
    c = c.replace("patch('context_manager.extractor", "patch('core.state.extractor")
    c = c.replace("patch('context_manager.", "patch('core.state.")
    c = c.replace("import context_manager", "import core.state as context_manager")
    with open(p, 'w') as f: f.write(c)

# fix test_memory.py
p = 'tests/test_memory.py'
if os.path.exists(p):
    with open(p, 'r') as f: c = f.read()
    c = re.sub(r'import\s+memory\.profile\s+as\s+memory\.long_term\s+as\s+retriever', 'import memory.long_term as retriever', c)
    with open(p, 'w') as f: f.write(c)
    
# fix test_router.py
p = 'tests/test_router.py'
if os.path.exists(p):
    with open(p, 'r') as f: c = f.read()
    c = re.sub(r'import\s+conversation\.history\s+as\s+conversation\.responses\s+as\s+response_policy', 'import conversation.responses as response_policy', c)
    with open(p, 'w') as f: f.write(c)

