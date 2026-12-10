# Per-question: every intermediate answer is an OpenIE entity of its gold passage AND every dependent gold passage contains the referenced answer (entity or text)
import json, re, collections, sys
exec(open('reach.py').read().split('for part in sys.argv')[0])
for part in sys.argv[1:]:
    st=collections.defaultdict(lambda:[0,0,0])
    for qid in split[part]:
        x=d[qid]; dec=x['question_decomposition']; hop=qid[:4]
        ok_val=ok_link=True
        for k,h in enumerate(dec):
            p=x['paragraphs'][h['paragraph_support_idx']]
            dd=by_text[norm(p['paragraph_text'])[:200]]
            ents=[norm(e) for e in dd.get('extracted_entities',[])]
            if k<len(dec)-1 and not match(h['answer'],[norm(e) for e in ents]): ok_val=False
            for r in [int(z)-1 for z in re.findall(r'#(\d)',h['question'])]:
                a=dec[r]['answer']
                if not (match(a,ents) or norm(a) in norm(p['title']+' '+p['paragraph_text'])): ok_link=False
        s=st[hop]; s[0]+=1; s[1]+=ok_link; s[2]+=(ok_link and ok_val)
    for h,(n,l,b) in sorted(st.items()): print(part,h,'n',n,'all links reachable',f'{100*l/n:.1f}%','+ all values are entities',f'{100*b/n:.1f}%')
