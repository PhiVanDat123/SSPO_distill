import json, glob, sys
from collections import Counter, defaultdict

def stats(root):
    n=0; correct=0; gold_ll=0.0; margin=0.0
    pred=Counter(); acc_by_gold=defaultdict(lambda:[0,0]); per_subj={}
    for f in sorted(glob.glob(f'{root}/samples_mmlu_*.jsonl')):
        subj=f.split('samples_mmlu_')[1].rsplit('_2026',1)[0]; sc=[0,0]
        for line in open(f):
            d=json.loads(line)
            lls=[float(r[0][0]) for r in d['resps']]
            g=d['doc']['answer']; p=max(range(4), key=lambda i:lls[i])
            srt=sorted(lls, reverse=True)
            n+=1; sc[1]+=1; acc_by_gold[g][1]+=1
            if p==g: correct+=1; sc[0]+=1; acc_by_gold[g][0]+=1
            gold_ll+=lls[g]; margin+=srt[0]-srt[1]; pred[p]+=1
        per_subj[subj]=sc
    return dict(n=n, acc=correct/n, gold_ll=gold_ll/n, margin=margin/n,
        pred={'ABCD'[k]: round(v/n,4) for k,v in sorted(pred.items())},
        acc_by_gold={'ABCD'[k]: round(v[0]/v[1],4) for k,v in sorted(acc_by_gold.items())},
        per_subj={k: v[0]/v[1] for k,v in per_subj.items()})

a=stats(sys.argv[1]); b=stats(sys.argv[2])  # a=SSPO, b=student
print('=== SSPO model ===');  print({k:v for k,v in a.items() if k!='per_subj'})
print('=== SFT student ==='); print({k:v for k,v in b.items() if k!='per_subj'})
diffs=sorted(((a['per_subj'][s]-b['per_subj'][s], s) for s in a['per_subj']), key=lambda x:x[0])
print('=== worst 10 subjects (SSPO - student) ===')
for d,s in diffs[:10]: print(f'{d*100:+.1f}  {s}')
print('=== best 10 subjects ===')
for d,s in diffs[-10:]: print(f'{d*100:+.1f}  {s}')
