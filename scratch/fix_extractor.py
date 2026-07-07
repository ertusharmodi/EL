import os
import re

p = 'memory/extractor.py'
with open(p, 'r') as f:
    c = f.read()

# Remove the bad imports
c = re.sub(r'import\s+memory\.extractor\.llm\s+as\s+llm_extractor', '', c)
c = re.sub(r'import\s+memory\.extractor\.regex\s+as\s+regex_extractor', '', c)

# Replace the prefixes with direct function calls
c = c.replace('llm_extractor.', '')
c = c.replace('regex_extractor.', '')

with open(p, 'w') as f:
    f.write(c)
