import json, sys, os
t=open(sys.argv[1]).read(); g=json.load(open(sys.argv[2]))
d={'grid':g}
hp=os.path.join(os.path.dirname(os.path.abspath(sys.argv[2])),'hourly.json')
if os.path.exists(hp): d['hourly']=json.load(open(hp))
open(sys.argv[3],'w').write(t.replace('/*DATA*/',json.dumps(d,separators=(',',':')).replace('<','\\u003c')))
