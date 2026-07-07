import os
import re

for root, _, files in os.walk('.'):
    if '.venv' in root or '.git' in root or 'scratch' in root or '.pytest_cache' in root:
        continue
    for file in files:
        if file.endswith('.py'):
            path = os.path.join(root, file)
            with open(path, 'r') as f:
                content = f.read()
            
            # fix duplicate as: "import A.B as A.B as C" -> "import A.B as C"
            content = re.sub(r'import\s+([\w\.]+)\s+as\s+\1\s+as\s+([\w\.]+)', r'import \1 as \2', content)
            
            # fix "import llm.chat as llm.chat as llm.fast_path as fast_path"
            content = re.sub(r'import\s+[\w\.]+\s+as\s+[\w\.]+\s+as\s+([\w\.]+)\s+as\s+([\w\.]+)', r'import \1 as \2', content)
            
            # fix "import audio.record.record as audio.playback"
            content = re.sub(r'import\s+audio\.record\.record\s+as\s+[\w\.]+', r'import audio.playback', content)

            # fix "import memory.profile as memory.profile as memory.extractor as extractor"
            content = re.sub(r'import\s+[\w\.]+\s+as\s+[\w\.]+\s+as\s+([\w\.]+)\s+as\s+([\w\.]+)', r'import \1 as \2', content)
            content = re.sub(r'import\s+memory\.profile\s+as\s+memory\.extractor\s+as\s+extractor', r'import memory.extractor as extractor', content)
            content = re.sub(r'import\s+memory\.profile\s+as\s+memory\.profile\s+as\s+memory', r'import memory.profile as memory', content)

            with open(path, 'w') as f:
                f.write(content)
