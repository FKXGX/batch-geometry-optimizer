from lab import *
if __name__=='__main__':
    grid=json.load(open('speech_rates.json'))
    batch('long','isolet','speech',grid,range(601,609),320,workers=2)
