"""Checks that DESIGN.md is append-only: every checksum recorded in logs/design.sha256 must match the file cut at an earlier line."""
import hashlib,os
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); L=open(R+'/DESIGN.md').read().split('\n')
h={}
for i in range(1,len(L)+1):
    t='\n'.join(L[:i])
    for u in (t,t+'\n'): h.setdefault(hashlib.sha256(u.encode()).hexdigest(),i)
for l in open(R+'/logs/design.sha256'):
    s,f=l.split()
    if f=='DESIGN.md': print(s[:12],'matches the first %d lines'%h[s] if s in h else 'NO MATCH')
