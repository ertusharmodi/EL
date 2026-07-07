import os
import re

def fix(path):
    if not os.path.exists(path): return
    with open(path, 'r') as f:
        lines = f.readlines()
    
    new_lines = []
    for line in lines:
        if "sys.modules['audio']" in line: continue
        if "sys.modules['tts']" in line: continue
        if "sys.modules.setdefault(\"audio\"" in line: continue
        if "sys.modules.setdefault(\"tts\"" in line: continue
        
        # for elevenlabs, just set elevenlabs.client too
        if "sys.modules['elevenlabs']" in line or "sys.modules.setdefault(\"elevenlabs\"" in line:
            new_lines.append(line)
            indent = line[:len(line) - len(line.lstrip())]
            if ".setdefault" in line:
                new_lines.append(indent + "sys.modules.setdefault(\"elevenlabs.client\", MagicMock())\n")
            else:
                new_lines.append(indent + "sys.modules['elevenlabs.client'] = MagicMock()\n")
            continue
            
        new_lines.append(line)
        
    with open(path, 'w') as f:
        f.writelines(new_lines)

for f in os.listdir('tests'):
    if f.endswith('.py'):
        fix(os.path.join('tests', f))
