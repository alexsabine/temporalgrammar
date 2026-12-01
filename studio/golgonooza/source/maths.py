# Lesson four, "Golgonooza": count the makers. Every number on screen comes from here. Deterministic. Run: python3 maths.py -> maths.json
# A system is drawn as dots and arrows. An arrow X -> Y means "X is needed to make or renew Y". A line is drawn round what we call the system.
# NEEDS      = the system's own parts, plus every outside thing with an arrow into it.
# REMADE     = the parts that have at least one maker inside the line (the system renews them itself, given its supplies).
# CLOSURE    = REMADE / NEEDS: the share of what it needs that it makes for itself.
# These maps are our simplifications, chosen to be easy to check, not measurements.
import numpy as np, json
def count(name,inside,outside,edges,note):
    remade=[p for p in inside if any(a in inside for a,b in edges if b==p)]; makers_out=[o for o in outside if any(a==o and b in inside for a,b in edges)]
    back=[(a,b) for a,b in edges if a in inside and b in outside]                       # arrows from the system out to its own outside makers: making-with
    needs=len(inside)+len(makers_out); return dict(name=name,inside=inside,outside=makers_out,edges=edges,remade=remade,needs=needs,closure=len(remade)/needs,arrows_in=sum(1 for a,b in edges if a in outside and b in inside),arrows_back=back,note=note)
G={}
# a. The textbook ring: three catalysts, each helping to make the next from a food the ring does not make.
G['ring']=count('a ring of three catalysts',['A','B','C'],['food'],[('A','B'),('B','C'),('C','A'),('food','A'),('food','B'),('food','C')],'Each catalyst is made with the help of another; the raw material is supplied.')
# b. A living cell. Membrane, enzymes and ribosomes are rebuilt by the cell's own machinery; the genes are copied by its enzymes.
#    Outside: food, energy, and the parent cell it came from (no cell has been seen to arise except from a cell).
G['cell']=count('a living cell',['membrane','enzymes','ribosomes','genes'],['food','energy','parent cell'],
  [('enzymes','membrane'),('ribosomes','enzymes'),('genes','enzymes'),('enzymes','ribosomes'),('genes','ribosomes'),('enzymes','genes'),('membrane','enzymes'),
   ('food','membrane'),('food','enzymes'),('energy','enzymes'),('energy','ribosomes'),('parent cell','genes'),('parent cell','membrane')],'A cell does make its own skin. It does not make its food, its energy, or the cell it came from.')
# c. A honeybee colony. Workers build comb, rear workers and queens, and make stores from nectar. Outside: flowers, water, weather, a hollow to live in, and drones of other colonies.
#    The flowers in turn are pollinated by the bees: an arrow back across the line.
G['hive']=count('a beehive',['workers','queen','comb','stores'],['flowers','water','weather','a hollow','other hives'],
  [('workers','comb'),('workers','stores'),('workers','queen'),('queen','workers'),('workers','workers'),('stores','workers'),('comb','stores'),
   ('flowers','stores'),('water','workers'),('weather','workers'),('a hollow','comb'),('other hives','queen'),('workers','flowers')],'The bees need the flowers, and many flowers need the bees.')
# c2. A cord-forming fungus on the forest floor, as in the museum's model. It rebuilds its own threads, tips and junctions from what it takes up.
G['fungus']=count('a fungus in the soil',['threads','growing tips','junctions'],['dead wood','water','soil','the colony it came from'],
  [('growing tips','threads'),('threads','growing tips'),('growing tips','junctions'),('threads','junctions'),('junctions','threads'),
   ('dead wood','threads'),('dead wood','growing tips'),('water','growing tips'),('soil','threads'),('the colony it came from','threads')],'It remakes its threads. It does not make the wood it feeds on.')
# e. A machine that learns, in training and in use. Training rewrites the weights: that is the one thing it renews itself.
ML_in=['weights']; ML_out=['training text','goals','tests','chips','power','correction by people','the questions asked']
ML_e=[('weights','weights')]+[(o,'weights') for o in ML_out]
G['ml']=count('a machine that learns',ML_in,ML_out,ML_e,'Training rewrites the weights. Everything else is supplied.')
# The generous case: grant that it writes its own practice text and marks its own tests. Those two move inside the line.
ML2_in=['weights','practice text','tests']; ML2_out=['goals','chips','power','correction by people','the questions asked']
ML2_e=[('weights','weights'),('weights','practice text'),('weights','tests'),('practice text','weights'),('tests','weights')]+[(o,'weights') for o in ML2_out]
G['ml_generous']=count('the same, granted its own text and tests',ML2_in,ML2_out,ML2_e,'Even so, goals, chips, power, correction and questions come from outside.')
# The most generous case: grant it its own questions too (and the mending of its own code, which is part of how the weights and tests are remade).
ML3_in=['weights','practice text','tests','the questions asked']; ML3_out=['goals','chips','power','correction by people']
ML3_e=[('weights','weights'),('weights','practice text'),('weights','tests'),('weights','the questions asked'),('practice text','weights'),('tests','weights'),('the questions asked','weights')]+[(o,'weights') for o in ML3_out]
G['ml_most']=count('the same, granted its own questions as well',ML3_in,ML3_out,ML3_e,'What it is for, who corrects it, chips and power still come from outside.')
# d. A language: a mesh. 3 generations x 8 speakers; each speaker's words come from 3 people of the generation before and 2 of their own.
r=np.random.default_rng(1804); gen=3; per=8; nodes=[(g,i) for g in range(gen) for i in range(per)]; edges=[]
for g in range(gen):
    for i in range(per):
        if g>0:
            for j in r.choice(per,3,replace=False): edges.append(((g-1,int(j)),(g,i)))
        for j in r.choice([q for q in range(per) if q!=i],2,replace=False): edges.append(((g,int(j)),(g,i)))
def crossing(S):                                    # share of the maker-arrows into a chosen group that come from outside it
    into=[(a,b) for a,b in edges if b in S]; return sum(1 for a,b in into if a not in S)/max(1,len(into))
trials={}
for m in (1,2,4,8,12,16,20,24):
    v=[]
    for _ in range(400):
        idx=r.choice(len(nodes),m,replace=False); v.append(crossing({nodes[k] for k in idx}))
    trials[m]=float(np.mean(v))
one_gen=crossing({(2,i) for i in range(per)}); alone=float(np.mean([crossing({n}) for n in nodes if n[0]>0]))
G['language']=dict(name='a language',nodes=[list(n) for n in nodes],edges=[[list(a),list(b)] for a,b in edges],crossing_by_group_size=trials,crossing_for_one_speaker=alone,crossing_for_the_living_generation=float(one_gen),
                   note='Draw the line round any group smaller than everyone, the dead included, and makers are left outside it.')
# The knock test. Each thing has a level, 1 when whole. A part the system remakes grows back towards whatever its outside supplies allow, so long as its inside makers still work.
# An outside maker is held wherever it is put: nothing inside the line can restore it, and what depends on it sinks to match.
def knock(g,target,steps=60,rate=.18):
    names=g['inside']+g['outside']; x={n:1. for n in names}; x[target]=.3; tr={n:[] for n in names}
    for _ in range(steps):
        new=dict(x)
        for p in g['remade']:
            ins=[a for a,b in g['edges'] if b==p and a in g['inside']]; outs=[a for a,b in g['edges'] if b==p and a in g['outside']]
            cap=min([x[a] for a in outs] or [1.]); alive=max(x[a] for a in ins)>.05; new[p]=x[p]+rate*((cap if alive else 0.)-x[p])
        x=new
        for n in names: tr[n].append(round(x[n],4))
    return tr
K={}
for key,targets in (('ring',['B','food']),('ml',['weights','goals']),('hive',['comb','flowers'])):
    g=G[key]
    for tg in targets:
        tr=knock(g,tg); K[f'{key}:{tg}']=dict(trace=tr[tg],final=tr[tg][-1],restored=bool(tr[tg][-1]>.95),others_final={n:v[-1] for n,v in tr.items() if n!=tg},others_trace={n:v for n,v in tr.items() if n!=tg and n in g['inside']})
# The published-style check we reproduce as an illustration: a small mathematical loop that renews its own starting point. Numbers read from the stored result, not recomputed.
P=json.load(open('/home/user/Phoenix-1-/MUSEUM/library/results/mm-rosen-closure.json'))
LOOP=dict(makers=['its starting point','its drive','its friction','its half-turn','its landscape','its coupling','its carry-over'],restored=['its starting point'],closure=1/7,verdict=P.get('verdict'),stored_result=P.get('result','')[:600])
OUT=dict(graphs=G,knock=K,loop=LOOP); json.dump(OUT,open('maths.json','w'),indent=0)
for k in ('ring','cell','hive','fungus','ml','ml_generous','ml_most'): g=G[k]; print(k,len(g['remade']),'of',g['needs'],round(g['closure'],3),'outside:',g['outside'],'back:',g['arrows_back'])
print('language crossing',{k:round(v,2) for k,v in trials.items()},'one speaker',round(alone,2),'living generation',round(one_gen,2)); print({k:(v['final'],v['restored']) for k,v in K.items()}); print(LOOP['verdict'],LOOP['stored_result'][:300])
