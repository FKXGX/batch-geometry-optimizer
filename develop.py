from lab import *
g={k:[.0025,.005] for k in ['input','joint','mix_0.25','overlap_1','novelty_2','gain_0.25','gain_3','contrast_1','split_1','damped_0.25','damped_4','damped_16']}
g['muon']=[.03,.06]
batch('refine','fashion','proxy',g,[21,22,23],160,workers=2)
show('refine')
