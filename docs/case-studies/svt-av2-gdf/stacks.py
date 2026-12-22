import collections, sys, re
def load(path):
    out=[]
    for b in open(path).read().split('\n\n'):
        fr=[]
        for l in b.split('\n'):
            l=l.strip()
            if not l: continue
            p=l.split(None,1); fr.append(p[1].replace(' (inlined)','') if len(p)>1 else '?')
        if fr: out.append(fr)
    return out
if __name__=='__main__':
    st=load(sys.argv[1]); tot=len(st); pat=re.compile(sys.argv[2])
    c=collections.Counter()
    for fr in st:
        if pat.search(fr[0]):
            callers=[f for f in fr[1:] if not pat.search(f)][:int(sys.argv[3]) if len(sys.argv)>3 else 2]
            c[' <- '.join(callers)]+=1
    for k,v in c.most_common(15): print(f"{100*v/tot:5.2f}%  {k[:170]}")
