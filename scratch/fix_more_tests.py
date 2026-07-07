import re
import os

def fix_file(path):
    if not os.path.exists(path): return
    with open(path, 'r') as f:
        c = f.read()
    
    # Indentation errors and duplicate aliases
    c = re.sub(r'import\s+memory\.profile\s+as\s+memory\.manager\s+as\s+memory_manager', 'import memory.manager as memory_manager', c)
    c = re.sub(r'^\s+import conversation.intents as intent_classifier', 'import conversation.intents as intent_classifier', c, flags=re.MULTILINE)
    
    # tools imports in core/router.py
    if 'core/router.py' in path:
        c = c.replace('from tools import calculator, datetime_tool, system_tool, app_launcher', 'from tools import calculator, datetime_tool, system, launcher')
        c = c.replace('system_tool.', 'system.')
        c = c.replace('app_launcher.', 'launcher.')
        c = c.replace('tools.browser_tool', 'tools.browser')
    
    # test_reminders.py specific
    if 'test_reminders.py' in path:
        c = c.replace("patch('memory.get_profile')", "patch('memory.profile.get_profile')")
        c = c.replace("patch('audio.record.record.play')", "patch('audio.playback.play')")
        c = c.replace("patch('reminders.scheduler.audio.record')", "patch('audio.record.record')")
        c = c.replace("patch('reminders.scheduler.audio.playback.play')", "patch('audio.playback.play')")
        
    with open(path, 'w') as f:
        f.write(c)

files = [
    'tests/test_conversation.py',
    'tests/test_memory.py',
    'tests/test_reminders.py',
    'tests/test_router.py',
    'tests/test_tools.py',
    'core/router.py'
]

for p in files:
    fix_file(p)
