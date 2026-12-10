import json, sys
from collections import Counter, defaultdict
import numpy as np
sys.argv=['x']; exec(open('audit.py').read().split("RUNS = {")[0])
pct = lambda x: f'{100*x:.1f}'
data={s['id']:s for s in json.load(open(D/'musique.json'))}
split=json.load(open(D/'musique_split.json'))
def analyse(name, ranks_by_id, facts_by_id, em_by_id, ids):
    tab=defaultdict(list)
    for i in ids:
        s=data[i]; dec=s['question_decomposition']; dec=lit(dec) if isinstance(dec,str) else dec
        ents={norm(x) for f in facts_by_id[i] for x in (f[0],f[2])}-{''}
        a1=norm(dec[0]['answer'])
        k='in_facts' if any(a1 in e or (len(e)>=4 and e in a1) for e in ents) else 'unseen'
        g=gold_docs(s,'musique'); rk=dict(zip([x[2] for x in g], ranks_by_id[i]))
        h1=rk.get(dec[0]['paragraph_support_idx']); later=[rk.get(st['paragraph_support_idx']) for st in dec[1:]]
        hit=lambda x: x is not None and x<=5
        tab[(i[:4],k)].append((hit(h1), np.mean([hit(x) for x in later]), all(hit(x) for x in ranks_by_id[i]), em_by_id.get(i,np.nan), len(facts_by_id[i])==0))
    print(f'== {name}: hop,a1-status: n | hop1 para R@5 | later-hop R@5 | full@5 | EM | empty-filter')
    for key in sorted(tab):
        v=np.array(tab[key],dtype=float)
        print(key, len(v), *[pct(np.nanmean(v[:,j])) for j in range(4)], int(v[:,4].sum()))
# test, Luna CE+triples
for f,tag in (('per_question_hipporag_gpt-6-luna_link_short_test.jsonl','test luna_link_short'),('per_question_hipporag_gpt-6-luna_select20_test.jsonl','test luna_select20')):
    rr=rows(O/'musique'/f); ids=[i for i in split['test'] if i in rr]
    analyse(tag,{i:rr[i]['gold_ranks'] for i in ids},{i:rr[i]['filtered_facts'] for i in ids},{i:rr[i]['em'] for i in ids},ids)
# dev: Luna filter facts from 1000-run, ranks from sweep_link_dev CE+triples config
base=rows(O/'musique'/'per_question_hipporag_gpt-6-luna.jsonl')
sw=json.load(open(O/'musique'/'sweep_link_dev.json'))
cfg='rerank_model_name=BAAI/bge-reranker-v2-m3 rerank_pool=20 rerank_weight=0 rerank_link_weight=2'
ids=split['dev']
analyse('dev CE+triples (EM from base run, not matching)',{i:sw[cfg][i] for i in ids},{i:base[i]['filtered_facts'] for i in ids},{i:np.nan for i in ids},ids)
# overall hop-1 answer status on dev
c=Counter()
for i in ids:
    s=data[i]; dec=s['question_decomposition']; dec=lit(dec) if isinstance(dec,str) else dec
    ents={norm(x) for f in base[i]['filtered_facts'] for x in (f[0],f[2])}-{''}; a1=norm(dec[0]['answer'])
    c[(a1 in norm(s['question']), any(a1 in e or (len(e)>=4 and e in a1) for e in ents))]+=1
print('dev a1 (in_q,in_facts):',dict(c))
# short / numeric hop-1 answers (loose-match risk)
a1s=[norm((lit(data[i]['question_decomposition']) if isinstance(data[i]['question_decomposition'],str) else data[i]['question_decomposition'])[0]['answer']) for i in split['test']]
print('test hop-1 answers len<=3 chars:',sum(len(a)<=3 for a in a1s),' purely numeric:',sum(a.replace(' ','').isdigit() for a in a1s))
