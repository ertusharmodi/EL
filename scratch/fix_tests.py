import re
import os

# fix test_tools.py
p = 'tests/test_tools.py'
if os.path.exists(p):
    with open(p, 'r') as f:
        c = f.read()
    c = c.replace('from tools import calculator, datetime_tool, system_tool, app_launcher', 'from tools import calculator, datetime_tool, system, launcher')
    c = c.replace('system_tool.', 'system.')
    c = c.replace('app_launcher.', 'launcher.')
    c = c.replace('from tools.browser_tool', 'from tools.browser')
    with open(p, 'w') as f:
        f.write(c)

# fix test_conversation.py
p = 'tests/test_conversation.py'
if os.path.exists(p):
    with open(p, 'r') as f:
        c = f.read()
    c = re.sub(r'^\s*import\s+memory\.profile\s+as\s+memory$', 'import memory.profile as memory', c, flags=re.MULTILINE)
    with open(p, 'w') as f:
        f.write(c)

# fix test_memory.py
p = 'tests/test_memory.py'
if os.path.exists(p):
    with open(p, 'r') as f:
        c = f.read()
    c = re.sub(r'import\s+memory\.profile\s+as\s+memory\.extractor\s+as\s+llm_extractor', 'import memory.extractor as llm_extractor', c)
    c = re.sub(r'import\s+memory\.profile\s+as\s+memory\.extractor\s+as\s+regex_extractor', 'import memory.extractor as regex_extractor', c)
    c = re.sub(r'import\s+memory\.profile\s+as\s+memory\.profile\s+as\s+memory', 'import memory.profile as memory', c)
    with open(p, 'w') as f:
        f.write(c)

# fix test_router.py
p = 'tests/test_router.py'
if os.path.exists(p):
    with open(p, 'r') as f:
        c = f.read()
    c = re.sub(r'^\s*import\s+llm\.chat\s+as\s+llm\.fast_path\s+as\s+fast_path', 'import llm.fast_path as fast_path', c, flags=re.MULTILINE)
    with open(p, 'w') as f:
        f.write(c)
        
# fix test_reminders.py
p = 'tests/test_reminders.py'
if os.path.exists(p):
    with open(p, 'r') as f:
        c = f.read()
    c = re.sub(r'import\s+audio\.record\.record\s+as\s+audio\.playback', 'import audio.playback', c)
    c = c.replace("patch('audio.record.record.play')", "patch('audio.playback.play')")
    c = c.replace("patch('reminders.scheduler.audio.record.record')", "patch('audio.playback')")
    with open(p, 'w') as f:
        f.write(c)

