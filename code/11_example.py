"""Constructed example for the schematic (not a public record)."""
import json,numpy as np
V,L=412000,326250; out={}
for d in (0,1,2,3):
    r=round(100*L/V,d); h=.5*10**-d; P=[(v,l) for v in range(410000,420000,1000) for l in range(320000,330000,50) if abs(100*l/v-r)<=h]; out[d]=dict(r=r,n=len(P),pairs=P if d>=2 else P[:0]); print(d,r,len(P),P if d>=2 else '')
json.dump(out,open('results/example.json','w'))
