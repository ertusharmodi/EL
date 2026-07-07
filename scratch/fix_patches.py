import os
import re

def fix(path, old, new):
    if not os.path.exists(path): return
    with open(path, 'r') as f: c = f.read()
    c = c.replace(old, new)
    with open(path, 'w') as f: f.write(c)

# test_memory.py
p = 'tests/test_memory.py'
fix(p, "patch(\"llm_extractor.", "patch(\"memory.extractor.")
fix(p, "patch('memory_retriever.", "patch('memory.short_term.")

# test_router.py
p = 'tests/test_router.py'
fix(p, "patch(\"llm.chat\")", "patch(\"llm.chat.chat\")")
fix(p, "patch('llm.chat')", "patch('llm.chat.chat')")
fix(p, "patch('retriever.retrieve_direct_answer')", "patch('memory.long_term.retrieve_direct_answer')")
fix(p, "patch('memory_manager.get_summary')", "patch('memory.manager.get_summary')")
fix(p, "patch('extractor.run_extraction_and_save')", "patch('memory.extractor.run_extraction_and_save')")

# test_reminders.py
# let's try replacing import audio.playback with just import audio and see what happens, or maybe from audio import playback
p = 'tests/test_reminders.py'
with open(p, 'r') as f: c = f.read()
c = c.replace('import audio.playback', 'import audio\nimport audio.playback')
with open(p, 'w') as f: f.write(c)
