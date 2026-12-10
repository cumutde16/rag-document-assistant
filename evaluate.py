"""Evaluate retrieval with document-level recall and reciprocal rank."""
import argparse
import json
from pathlib import Path
from statistics import mean
from rag import Retriever, load_directory


def evaluate(retriever, cases, k=3):
    rows=[]
    for case in cases:
        expected=set(case['sources'])
        if not expected:
            raise ValueError('Each evaluation case needs relevant sources')
        retrieved=list(dict.fromkeys(c.source for c,_ in retriever.search(case['question'],k=k)))
        rank=next((i for i,s in enumerate(retrieved,1) if s in expected),None)
        rows.append({'question':case['question'],'retrieved':retrieved,'recall':len(expected.intersection(retrieved))/len(expected),'reciprocal_rank':1/rank if rank else 0})
    if not rows:
        raise ValueError('Empty evaluation set')
    return {'k':k,'cases':len(rows),'mean_recall':mean(r['recall'] for r in rows),'mrr':mean(r['reciprocal_rank'] for r in rows),'details':rows}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--docs',default='examples/docs')
    p.add_argument('--cases',default='examples/questions.json')
    p.add_argument('--k',type=int,default=3)
    p.add_argument('--output',default='report.json')
    a=p.parse_args()
    report=evaluate(Retriever(load_directory(a.docs)),json.loads(Path(a.cases).read_text()),a.k)
    result=json.dumps(report,indent=2)
    Path(a.output).write_text(result+'\n'); print(result)
