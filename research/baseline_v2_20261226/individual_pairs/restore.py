from common import *
for i in range(10):
 Path('scratch/full'+str(i)+'.json').write_text(json.dumps(rd('fullsummary'+str(i))))
