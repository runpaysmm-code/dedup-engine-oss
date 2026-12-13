"""Independent global value projection controls."""
import copy
import unittest
from types import SimpleNamespace
from dedup_engine.catalog.global_value_recovery import fallback_tail, safe_text, supported_title_values, project_global_values
from dedup_engine.learning.hierarchical_values import Hierarchy


class GlobalValueTests(unittest.TestCase):
    def test_fallback_boundary_and_negation(self):
        self.assertEqual(fallback_tail("Brand Series 1 8/32GB Black", "series 1", {"gb"}), "black")
        self.assertIsNone(fallback_tail("Brand Series 1 32GB not black", "series 1", {"gb"}))
        self.assertIsNone(fallback_tail("Series 1 Series 1 32GB black", "series 1", {"gb"}))
        self.assertIsNone(fallback_tail("Brand Series 1 Black", "series 1", {"gb"}))
        self.assertFalse(safe_text("without black"))

    def test_role_guard_and_multi_membership(self):
        state={"root":lambda x:x,"rows":{(("a",),"dark black","black"),(("b",),"dark black","black")},
               "accepted":{"black":("black",2,2),"green":("green",2,2)},
               "targets":("black","green"),"token_rank":{"black":("black",1,1),"green":("green",1,1)}}
        h=SimpleNamespace(learn=lambda *args:state,semantic=lambda f,q,t:(q,1,1) if q in t else (None,0,0),min_families=2)
        def resolve(value,result):
            return supported_title_values(h,(1,"detail"),(1,"global"),value,("other",),result)
        self.assertEqual(resolve("black",{"global_value":"black","specific":"black"}),("black",))
        self.assertEqual(resolve("dark black",{"global_value":"black","specific":"dark black"}),("black",))
        self.assertEqual(resolve("black case",{"global_value":"black","specific":"black case"}),())
        self.assertEqual(resolve("black green",{"specific":"black green"}),("black","green"))
        self.assertEqual(resolve("not black",{"global_value":"black","specific":"not black"}),())
        # Same-family explicit whole expression is not independent positive
        # evidence, but rules out a speculative split into two classes.
        all_state={**state,"rows":state["rows"] | {(("other",),"black green","black")}}
        h.learn=lambda *args: state if len(args)==3 else all_state
        self.assertEqual(resolve("black green",{"specific":"black green"}),())

    def test_neutral_modifier_requires_independent_observed_roles(self):
        state={"root":lambda x:x,
               "rows":{(("a",),"matte dark black","black"),(("b",),"matte bright green","green")},
               "accepted":{"black":("black",2,2),"green":("green",2,2)},
               "targets":("black","green"),"token_rank":{"matte":(None,0.,0.)}}
        h=SimpleNamespace(learn=lambda *args:state,semantic=lambda f,q,t:(q,1,1) if q in t else (None,0,0),min_families=2)
        def decide(text,value="black"):
            return supported_title_values(h,(1,"detail"),(1,"global"),text,("other",),
                                          {"global_value":value,"specific":text},extended_roles=True)
        self.assertEqual(decide("matte black"),("black",))
        self.assertEqual(supported_title_values(h,(1,"detail"),(1,"global"),"matte black",("other",),{"global_value":"black"}),())
        self.assertEqual(decide("matte green","green"),("green",))
        self.assertEqual(decide("unknown black"),())
        state["token_rank"]["matte"]=("green",.9,.1)
        self.assertEqual(decide("matte black"),())

    def test_observed_whole_role_requires_independent_class(self):
        independent={"root":lambda x:x,"rows":{(("a",),"dark gray","gray"),(("b",),"light gray","gray")},
                     "accepted":{"gray":("gray",2,2)},"targets":("gray","black"),
                     "token_rank":{"gray":("gray",1,1)}}
        all_rows={**independent,"rows":independent["rows"]|{(("target",),"metal gray","gray")}}
        h=SimpleNamespace(learn=lambda *args: independent if len(args)==3 else all_rows,
                          semantic=lambda f,q,t:(q,1,1) if q in t else (None,0,0),min_families=2)
        self.assertEqual(supported_title_values(h,(1,"detail"),(1,"global"),"metal gray",("target",),
                                               {"global_value":"gray","specific":"metal gray"},extended_roles=True),("gray",))
        self.assertEqual(supported_title_values(h,(1,"detail"),(1,"global"),"metal gray",("target",),
                                               {"specific":"metal gray"},extended_roles=True),())
        independent["accepted"]={}
        self.assertEqual(supported_title_values(h,(1,"detail"),(1,"global"),"metal gray",("target",),
                                               {"global_value":"gray","specific":"metal gray"},extended_roles=True),())

    def test_direct_literal_vocabulary_independent_support(self):
        state={"root":lambda x:x,"rows":{(("a",),"azure","blue"),(("b",),"ocean","blue")},
               "accepted":{},"targets":("blue",),"token_rank":{}}
        h=SimpleNamespace(learn=lambda *args:state,semantic=lambda f,q,t:(q,1,1) if q in t else (None,0,0),min_families=2)
        self.assertEqual(supported_title_values(h,(1,"detail"),(1,"global"),"blue",("other",),{},extended_roles=True),("blue",))
        self.assertEqual(supported_title_values(h,(1,"detail"),(1,"global"),"blue",("other",),{"global_value":"red"},extended_roles=True),())
        state["rows"]={(("a",),"azure","blue")}
        self.assertEqual(supported_title_values(h,(1,"detail"),(1,"global"),"blue",("other",),{},extended_roles=True),())

    def test_negated_training_values_excluded(self):
        d,g=(1,"detail"),(1,"general")
        raw={0:{d:{"not blue"},g:{"blue"}},1:{d:{"blue"},g:{"not blue"}},2:{d:{"dark blue"},g:{"blue"}}}
        signatures={i:{"known":True,"anchor":("series",str(i))} for i in raw}
        h=Hierarchy(raw,signatures,{(d,g)},lambda *args:[])
        self.assertEqual(h.rows[d,g],frozenset({(("series","2"),"dark blue","blue")}))

    def test_multiple_detail_fields_publish_once_or_abstain(self):
        d1,d2,g=(1,"detail one"),(1,"detail two"),(1,"finish")
        raw={}
        public={"products":[],"filters":{"specification":[]}}
        products=[];canonical=[];sig={}
        for i in range(7):
            color="blue" if i<2 else "red"
            if i<4:
                raw[i]={d1:{f"alpha {color}"},d2:{f"cool {color}"},g:{color}}
                specs=[{"category_id":1,"name":"finish","values":[color]}]
            elif i==4:
                raw[i]={d1:{"alpha blue"},d2:{"cool blue"}};specs=[]
            elif i==5:
                raw[i]={d1:{"alpha blue"},d2:{"cool red"}};specs=[]
            else:
                raw[i]={d1:{"alpha blue","alpha red"},d2:{"cool blue"}};specs=[]
            public["products"].append({"id":i,"members":[i],"specifications":specs})
            canonical.append({"canonical_id":i,"members":[i],"attributes":{}})
            products.append({"title":f"Series {i}","url_product":""})
            sig[i]={"known":True,"anchor":("series",str(i)),"raw_confirmed":True}
        public["filters"]["specification"]=[{"category_id":1,"name":"finish","value":v,"canonical_ids":ids}
                                              for v,ids in (("blue",[0,1]),("red",[2,3]))]
        state={"raw":raw,"signatures":sig,"relations":{(d1,g),(d2,g)},"vocabulary":{},"original":{"tails":{}}}
        def rank(f,q,targets):
            return sorted([(.95 if q.split()[-1]==v.split()[-1] else .2,v,q) for v in targets],reverse=True)
        before=copy.deepcopy(public)
        out,counts,review=project_global_values(public,canonical,products,state,{i:1 for i in raw},
                                               {i:"a" for i in raw},rank,include_unresolved=True)
        self.assertEqual(out["products"][4]["specifications"],[{"category_id":1,"name":"finish","values":["blue"]}])
        self.assertEqual(out["products"][5]["specifications"],[])
        self.assertEqual(out["products"][6]["specifications"],[])
        self.assertEqual(counts["new_fields"],1)
        self.assertEqual(counts["conflict_review"],2)
        self.assertEqual({r["canonical_id"] for r in review if r.get("status")=="conflict_review"},{5,6})
        self.assertEqual(public,before)

    def test_cache_is_instance_local(self):
        calls=[]
        def rank(f,q,targets):
            calls.append(q);return [(1.,x,q) for x in targets]
        h=Hierarchy({}, {}, [], rank)
        h.semantic((1,"f"),"x",("a","b"))
        h.semantic((1,"f"),"x",("a","b"))
        self.assertEqual(len(calls),1)
        other=Hierarchy({}, {}, [], rank)
        other.semantic((1,"f"),"x",("a","b"))
        self.assertEqual(len(calls),2)

    def test_projection_preserves_explicit_and_conflicting_fields(self):
        d,g=(1,"shade"),(1,"finish")
        products=[{"title":"Series 1 x","url_product":""},{"title":"Series 2 x","url_product":""}]
        state={"raw":{0:{g:{"black"}},1:{g:{"black","green"}}},
               "signatures":{},"relations":{(d,g)},"vocabulary":{},"original":{"tails":{}}}
        canonical=[{"canonical_id":i,"members":[i],"attributes":{}} for i in range(2)]
        public={"products":[{"id":0,"members":[0],"specifications":[{"category_id":1,"name":"finish","values":["black"]}]},{"id":1,"members":[1],"specifications":[]}],
                "filters":{"specification":[{"category_id":1,"name":"finish","value":"black","canonical_ids":[0]}]}}
        before=copy.deepcopy(public)
        out,counts,review=project_global_values(public,canonical,products,state,{0:1,1:1},{0:"a",1:"b"},lambda *args:[])
        self.assertEqual(out,before)
        self.assertEqual(public,before)
        self.assertEqual(counts["explicit_or_conflicting_withheld"],1)
        self.assertEqual(review,[])


if __name__=="__main__":
    unittest.main()
