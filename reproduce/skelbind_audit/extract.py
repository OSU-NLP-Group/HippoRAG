# Value-extraction coverage: is answer of hop k among OpenIE entities / triple args / text of its own gold passage?
import json, re, collections, sys
exec(open('reach.py').read().split('for part in sys.argv')[0])
for part in sys.argv[1:]:
    st=collections.Counter()
    for qid in split[part]:
        x=d[qid]; dec=x['question_decomposition']
        for k,h in enumerate(dec[:-1]):  # intermediate answers only
            p=x['paragraphs'][h['paragraph_support_idx']]
            dd=by_text.get(norm(p['paragraph_text'])[:200])
            if dd is None: continue
            a=h['answer']; st['n']+=1
            ents=[norm(e) for e in dd.get('extracted_entities',[])]
            args=[norm(z) for t in dd.get('extracted_triples',[]) for z in (t[0],t[2]) if len(t)==3]
            e=match(a,ents); tr=any(norm(a)==z for z in args)
            st['ent']+=e; st['triple_arg_exact']+=tr; st['text']+= norm(a) in norm(p['title']+' '+p['paragraph_text'])
            st['in_question']+= norm(a) in norm(x['question'])
    n=st['n']; print(part,'intermediate answers',n,{k:f'{100*v/n:.1f}%' for k,v in st.items() if k!='n'})
