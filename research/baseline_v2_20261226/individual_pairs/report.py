# Replay streams included only v1, candidate 22 and the new candidate.
# Skip comparison to the random control when either requested arm is absent.
from pathlib import Path
s=Path('pairs/analysis.py').read_text()
assert s.count('if old not in vals:continue')==1
exec(compile(s.replace('if old not in vals:continue','if old not in vals or new not in vals:continue'),'pairs/analysis.py','exec'))
