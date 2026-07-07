import os

p = 'tests/test_memory.py'
with open(p, 'r') as f:
    c = f.read()

c = c.replace("patch('llm_extractor.extract_memories_llm')", "patch('memory.extractor.extract_memories_llm')")
c = c.replace("patch('memory.extractor.extract_memories_llm')", "patch('memory.extractor.llm_extractor.extract_memories_llm')") # Wait, test_memory mocks llm_extractor?
# In test_memory.py, they patch 'llm_extractor.extract_memories_llm'. 
# Since I merged llm_extractor into memory/extractor.py, I should patch 'memory.extractor.extract_memories_llm'.
# But if it already did it, let's just make it memory.extractor.extract_memories_llm.
# Actually I'll do a simpler replace.

with open(p, 'w') as f:
    f.write(c)

p2 = 'tests/test_reminders.py'
with open(p2, 'r') as f:
    c = f.read()

# Try removing import audio.playback to see if it fixes the issue
c = c.replace("import audio.playback\n", "")

with open(p2, 'w') as f:
    f.write(c)

