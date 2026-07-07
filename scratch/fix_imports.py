import os
import re

mod_map = {
    'stt': 'stt.whisper_engine',
    'tts': 'tts.elevenlabs_engine',
    'llm': 'llm.chat',
    'fast_path': 'llm.fast_path',
    'intent_classifier': 'conversation.intents',
    'response_policy': 'conversation.responses',
    'conversation': 'conversation.history',
    'memory_manager': 'memory.manager',
    'extractor': 'memory.extractor',
    'memory_retriever': 'memory.short_term',
    'retriever': 'memory.long_term',
    'memory': 'memory.profile',
    'app_launcher': 'tools.launcher',
    'browser_tool': 'tools.browser',
    'calculator_tool': 'tools.calculator',
    'system_tool': 'tools.system',
    'datetime_tool': 'tools.datetime_tool',
    'tool_router': 'core.router',
    'context_manager': 'core.state',
    'logger': 'utils.logger',
    'speech_sanity': 'utils.helpers',
    'speech_corrector': 'utils.helpers',
    'context_resolver': 'utils.helpers',
    'audio': 'audio.record',
    'regex_extractor': 'memory.extractor',
    'llm_extractor': 'memory.extractor'
}

def replace_imports(content):
    for old, new in mod_map.items():
        # import old
        content = re.sub(rf'^import {old}\b', f'import {new} as {old}', content, flags=re.MULTILINE)
        content = re.sub(rf'^\s+import {old}\b', f'    import {new} as {old}', content, flags=re.MULTILINE)
        # from old import X
        content = re.sub(rf'^from {old} import', f'from {new} import', content, flags=re.MULTILINE)
        content = re.sub(rf'^\s+from {old} import', f'    from {new} import', content, flags=re.MULTILINE)
    return content

for root, _, files in os.walk('.'):
    if '.venv' in root or '.git' in root or 'scratch' in root or '.pytest_cache' in root:
        continue
    for file in files:
        if file.endswith('.py'):
            path = os.path.join(root, file)
            with open(path, 'r') as f:
                content = f.read()
            new_content = replace_imports(content)
            
            # Special case for audio.* replacements
            new_content = re.sub(r'\baudio\.calibrate_noise\b', 'audio.vad.calibrate_noise', new_content)
            new_content = re.sub(r'\baudio\.record_vad\b', 'audio.vad.record_vad', new_content)
            new_content = re.sub(r'\baudio\.record\b', 'audio.record.record', new_content)
            new_content = re.sub(r'\baudio\.play\b', 'audio.playback.play', new_content)
            
            if 'audio.vad' in new_content and 'import audio.vad' not in new_content:
                new_content = 'import audio.vad\n' + new_content
            if 'audio.playback' in new_content and 'import audio.playback' not in new_content:
                new_content = 'import audio.playback\n' + new_content
            
            if new_content != content:
                with open(path, 'w') as f:
                    f.write(new_content)
                print(f"Updated imports in {path}")
