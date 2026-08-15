import json, glob, sys
from collections import Counter
root = sys.argv[1]
files = sorted(glob.glob(f'{root}/samples_mmlu_*.jsonl'))
n=0; correct=0
gold_ll=0.0; top_ll=0.0; margin=0.0
pred_hist=Counter(); gold_hist=Counter()
per_subj={}
for f in files:
    subj=f.split('samples_mmlu_')[1].rsplit('_2026',1)[0]
    sc=[0,0]
    for line in open(f):
        d=json.loads(line)
        lls=[float(r[0][0]) for r in d['resps']]
        g=d['doc']['answer']
        pred=max(range(len(lls)), key=lambda i:lls[i])
        srt=sorted(lls, reverse=True)
        n+=1; sc[1]+=1
        if pred==g: correct+=1; sc[0]+=1
        gold_ll+=lls[g]; top_ll+=srt[0]; margin+=srt[0]-srt[1]
        pred_hist[pred]+=1; gold_hist[g]+=1
    per_subj[subj]=sc
print(json.dumps({
 'n':n, 'acc':correct/n, 'mean_gold_ll':gold_ll/n, 'mean_top_ll':top_ll/n,
 'mean_top2_margin':margin/n,
 'pred_hist':{'ABCD'[k]:round(v/n,4) for k,v in sorted(pred_hist.items())},
 'gold_hist':{'ABCD'[k]:round(v/n,4) for k,v in sorted(gold_hist.items())},
 'per_subj':{k:round(v[0]/v[1],4) for k,v in per_subj.items()},
}))
