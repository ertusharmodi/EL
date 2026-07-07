import re

with open('core/engine.py', 'r') as f:
    lines = f.readlines()

for i in range(len(lines)):
    if lines[i].startswith('    import '):
        # find the indentation of the next non-empty line
        for j in range(i+1, len(lines)):
            if lines[j].strip():
                next_indent = len(lines[j]) - len(lines[j].lstrip())
                # also check the previous line's indent
                prev_line = lines[i-1]
                prev_indent = len(prev_line) - len(prev_line.lstrip())
                
                # The import should match the next line's indentation, usually.
                # If the next line is more indented, or less, use next_indent.
                # Actually, let's just use next_indent.
                if next_indent > 0:
                    lines[i] = ' ' * next_indent + lines[i].lstrip()
                break

with open('core/engine.py', 'w') as f:
    f.writelines(lines)
