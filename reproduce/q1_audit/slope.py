import json,sys,glob,os
for ds in ['musique','2wikimultihopqa','hotpotqa']:
  for f in sorted(glob.glob(f'{ds}/per_question_*link_test.jsonl')+glob.glob(f'{ds}/per_question_*glm*test*.jsonl')):
    rows=[json.loads(l) for l in open(f)]
    if not rows or 'gold_ranks' not in rows[0]: print(f,'nofield',list(rows[0])[:12]); continue
    full=[r for r in rows if r['gold_ranks'] and all(x is not None and 0<=x<5 for x in r["gold_ranks"])]
    fs={id(r) for r in full}
    nf=[r for r in rows if id(r) not in fs]
    m=lambda L,k: round(100*sum(r.get(k) or 0 for r in L)/max(1,len(L)),1)
    print(os.path.basename(f)[-55:],len(rows),'full%',round(100*len(full)/len(rows),1),'EM|full',m(full,'em'),'EM|not',m(nf,'em'),'F1|full',m(full,'f1'),'F1|not',m(nf,'f1'))
