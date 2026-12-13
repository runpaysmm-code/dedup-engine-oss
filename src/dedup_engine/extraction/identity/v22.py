"""Stage 1: build category knowledge; stage 2: extract with no self-training."""
from collections import defaultdict
from types import MappingProxyType
import json
from .v2 import EngineV2
from .specification_learning import SpecificationSnapshot

def order(row):
    return json.dumps(row,sort_keys=True,ensure_ascii=False,default=str)

class EngineV22:
    def __init__(self,reference,batch=()):
        refs=defaultdict(list);incoming=defaultdict(list)
        for row in reference:refs[row.get('category')].append(row)
        for row in batch:incoming[row.get('category')].append(row)
        engines={};snapshots={}
        for c in sorted(refs.keys()|incoming.keys(),key=str):
            r=sorted(refs[c],key=order); q=sorted(incoming[c],key=order)
            e=EngineV2(r,q)
            snap=SpecificationSnapshot(r)
            e.base.model_engine.specification_snapshot=snap
            engines[c]=e;snapshots[c]=snap
        self.engines=MappingProxyType(engines);self.snapshots=MappingProxyType(snapshots)
        self.empty=EngineV2([],[])
    def extract(self,row):
        return self.engines.get(row.get('category'),self.empty).extract(row)
