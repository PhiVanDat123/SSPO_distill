import torch, glob, json, sys
from safetensors.torch import load_file
from collections import defaultdict

def load_model(path):
    sd = {}
    for f in sorted(glob.glob(f'{path}/*.safetensors')):
        sd.update(load_file(f, device='cpu'))
    return sd

student_dir = glob.glob('/workspace/.hf_home/hub/models--vukien2301--qwen3-1.7b-deita-sft-student/snapshots/*')[0]
final_dir = sys.argv[1]
a = load_model(student_dir); b = load_model(final_dir)
groups = defaultdict(lambda: [0.0, 0.0])  # [delta^2, base^2]
for k in a:
    if k not in b: print('missing in final:', k); continue
    d = (b[k].float() - a[k].float())
    base = a[k].float()
    if 'layers.' in k:
        layer = int(k.split('layers.')[1].split('.')[0])
        comp = k.split(f'layers.{layer}.')[1].rsplit('.weight',1)[0]
        groups[f'layer_{layer:02d}'][0] += d.pow(2).sum().item(); groups[f'layer_{layer:02d}'][1] += base.pow(2).sum().item()
        groups[f'comp_{comp}'][0] += d.pow(2).sum().item(); groups[f'comp_{comp}'][1] += base.pow(2).sum().item()
    else:
        groups[k][0] += d.pow(2).sum().item(); groups[k][1] += base.pow(2).sum().item()
out = {g: round((v[0]**0.5)/(v[1]**0.5+1e-12), 5) for g, v in groups.items()}
cfg = json.load(open(f'{final_dir}/config.json'))
out['_tie_word_embeddings'] = cfg.get('tie_word_embeddings')
print(json.dumps(dict(sorted(out.items())), indent=1))
