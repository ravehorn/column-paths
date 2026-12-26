"""Post hoc comparison on the exact same integer DS8 rows, per rendering."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from transfer import compare, rows_between, trace
from masks import tally


def paired(table,reference,mask,offset=0):
    width=mask.shape[1]
    P=[np.asarray(q['pixels'])+[offset,offset] for q in reference]
    D=[np.asarray(q['pixels']) for q in table['dynamic']]
    S=[np.asarray(q['pixels']) for q in table['straight']]
    p,extra=compare(D,P,width)
    s,_=compare(D,S,width)
    out=[]
    for i in sorted(set(p)&set(s)):
        paths=dict(P=P[p[i]['index']],S=S[s[i]['index']],D=D[i])
        rows=rows_between(*paths.values()).astype(int)
        x={k:np.floor(trace(t,rows)[:,0]+.5).astype(int) for k,t in paths.items()}
        labels={k:mask[rows,idx] for k,idx in x.items()}
        counts={k:tally(vals) for k,vals in labels.items()}
        counts['pair']=[i,p[i]['index'],s[i]['index']]
        counts['delta']={key:dict(
            gain=int(((labels['D']==3)&(labels[key]!=3)).sum()),
            loss=int(((labels['D']!=3)&(labels[key]==3)).sum()))
            for key in ['S','P']}
        out.append(counts)
    return dict(pairs=out,missed_by_us=extra,unmatched_ours=[i for i in range(len(D)) if i not in p])


def run(root):
    root=Path(root)
    ext=json.loads((root/'published.json').read_text())
    own=json.loads((root/'eval-t2.json').read_text())
    results={}
    for w,rec in ext.items():
        if not rec['external']['paths'] or not own[w]['dynamic']:
            continue
        mask=np.asarray(Image.open(root/'labels'/(w+'.png')))
        vals={}
        # Check both their work-to-grid convention and a half-pixel translation.
        for shift in (0,-.5,.5):
            out=paired(own[w],rec['external']['paths'],mask,shift)
            vals[str(shift)]=out
            print(w,shift,out['missed_by_us'],out['unmatched_ours'],
                  *[[sum(q[arm][stat] for q in out['pairs']) for stat in ['n','gap','ink','white','ignored','unknown']]
                    for arm in 'PSD'])
        results[w]=vals
    (root/'paired.json').write_text(json.dumps(results,indent=2))
    return results


if __name__=='__main__':
    import sys
    run(sys.argv[1])
