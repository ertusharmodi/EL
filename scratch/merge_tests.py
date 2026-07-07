import os

test_map = {
    'tests/test_memory.py': ['test_extractor.py', 'test_memory_recall.py', 'test_memory_retriever.py'],
    'tests/test_tools.py': ['test_tools.py'],
    'tests/test_router.py': ['test_fast_path.py', 'test_conversational_routing.py', 'test_conversational_v2.py', 'test_pipeline.py'],
    'tests/test_reminders.py': ['test_reminders.py'],
    'tests/test_conversation.py': ['test_conversation.py', 'test_conversation_session.py', 'test_context_manager.py'],
    'tests/test_audio.py': ['test_speech_sanity.py', 'test_speech_corrector.py'],
}

for target, sources in test_map.items():
    content = ""
    for src in sources:
        if os.path.exists(src):
            with open(src, 'r') as f:
                content += f"\n# --- FROM {src} ---\n"
                content += f.read()
            os.remove(src)
    with open(target, 'w') as f:
        f.write(content)

# Remove unused tests
unused = ['test_logging_validity.py', 'test_perf.py', 'test_voices.py']
for u in unused:
    if os.path.exists(u):
        os.remove(u)
        
