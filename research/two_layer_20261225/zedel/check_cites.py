import re
A=open('/home/claude/handover_20261223/handover/4_RESULTS_running.md').read().split('\n')
B=open('/home/claude/fresh_20261223/RESULTS_fresh_20261223.md').read().split('\n')
t=open('/home/claude/zedel/reconstruction_raw.md').read()
seen=set()
for l in t.split('\n'):
    for m in re.finditer(r'\b([AB]) (\d{1,4})(?: to (\d{1,4}))?',l):
        k=(m[1],int(m[2]))
        L=A if m[1]=='A' else B
        if k in seen: continue
        seen.add(k)
        ctx=l[max(0,m.start()-95):m.start()].replace('\n',' ')
        print(f"{m[0]:14}| {ctx[-90:]}\n               > {L[k[1]-1][:150]}")
print(len(seen))
