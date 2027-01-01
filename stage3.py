from lab import *
g={k:[.002,.005] for k in ['damped_16','input','gain_0.25','joint','mix_0.25','prior','adamw']}
g['muon']=[.025,.06]
for net in ('dense','conv'):
    batch('scale','fashion',net,g,[31,32],100,workers=2)
    show('scale','fashion',net)
