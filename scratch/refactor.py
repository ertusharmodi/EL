import os
import shutil

def write_file(path, content):
    with open(path, "w") as f:
        f.write(content)

def read_file(path):
    with open(path, "r") as f:
        return f.read()

# 1. Simple renames
renames = {
    "stt.py": "stt/whisper_engine.py",
    "tts.py": "tts/elevenlabs_engine.py",
    "llm.py": "llm/chat.py",
    "fast_path.py": "llm/fast_path.py",
    "intent_classifier.py": "conversation/intents.py",
    "response_policy.py": "conversation/responses.py",
    "conversation.py": "conversation/history.py",
    "memory_manager.py": "memory/manager.py",
    "extractor.py": "memory/extractor.py",
    "memory_retriever.py": "memory/short_term.py",
    "retriever.py": "memory/long_term.py",
    "memory.py": "memory/profile.py",
    "tools/app_launcher.py": "tools/launcher.py",
    "tools/browser_tool.py": "tools/browser.py",
    "tools/calculator_tool.py": "tools/calculator.py",
    "tools/system_tool.py": "tools/system.py",
    "tool_router.py": "core/router.py",
    "context_manager.py": "core/state.py",
    "logger.py": "utils/logger.py",
}

for src, dst in renames.items():
    if os.path.exists(src):
        shutil.move(src, dst)
        print(f"Moved {src} -> {dst}")

