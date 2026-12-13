"""Independent controls for guarded post-match cross-product consensus."""
import copy
import unittest
from itertools import combinations
from collections import defaultdict
from dedup_engine.catalog.consensus_recovery import recover
from dedup_engine.catalog.specification_facets import project_specifications
from dedup_engine.catalog.canonical_review import project_review
from dedup_engine.normalization.quantity import normalize_quantity
from dedup_engine.extraction.identity.v2 import key

F=(7,"surface treatment")
Q=(7,"mass")
C=(7,"configuration")
M=(7,"model")
TRUE="__boolean_true__"

def fixture(field=F,good="satin coating",bad="matte coating"):
    products=[];groups=[]
    def add(config,stores,values,brand="Vorelan"):
        ids=[]
        for store,value in zip(stores,values):
            i=len(products);ids.append(i)
            products.append({"title":f"{brand} Neral Q310 {config} GB","url_product":f"https://s{store}.example/{brand}-neral-q310-{config}-gb",
                "category_id":7,"store_id":store,"specifications":{"Brand":brand,"Model":"Neral Q310","Configuration":f"{config} GB",field[1]:value}})
        groups.append(ids);return ids[0]
    for x in (128,256,512,1024):
        add(x,(1,2),(good,good))
    target=add(2048,(1,3),(good,bad))
    return products,groups,target,field,normalize_quantity(good),normalize_quantity(bad)

def build(data):
    products,groups,target,field,good,bad=data
    raw={i:{(7,key(n)):{normalize_quantity(v)} for n,v in p["specifications"].items()} for i,p in enumerate(products)}
    sig={i:{"known":True,"anchor":("neral","q310"),"filter":M,"raw_confirmed":True} for i in raw}
    records=[];pairs={}
    for ms in groups:
        fields=defaultdict(lambda:{"present":defaultdict(list),"absent":{}})
        for i in ms:
            for n,v in products[i]["specifications"].items():
                f=(7,key(n));vv=normalize_quantity(v)
                fields[f]["present"][vv].append({"pid":i,"source":"original","raw":v})
        pending={f:list(a["present"]) for f,a in fields.items() if len(a["present"])>1}
        records.append({"canonical_id":min(ms),"members":ms,"status":"merged" if len(ms)>1 else "singleton","attributes":dict(fields),"review_pending":pending})
        for a,b in combinations(sorted(ms),2):
            soft=[(f,next(iter(raw[a][f])),next(iter(raw[b][f])),1.0) for f in pending]
            pairs[a,b]={"status":"eligible","hard":[],"soft":soft}
    cat={"products":[{"id":r["canonical_id"],"members":r["members"]} for r in records],"filters":{}}
    cat,_=project_specifications(cat,records,set(),{},products,boolean_true=TRUE)
    cat,_=project_review(cat,records,products,set(),{},pairs,boolean_true=TRUE)
    state={"raw":raw,"signatures":sig,"vocabulary":{}}
    cats={i:p["category_id"] for i,p in enumerate(products)}
    stores={i:p["store_id"] for i,p in enumerate(products)}
    return cat,records,products,state,cats,stores,pairs,set(),{},TRUE

def run(data,mutate=None):
    args=build(data)
    if mutate:mutate(args)
    frozen=copy.deepcopy(args)
    out,report=recover(*args)
    assert args==frozen
    def fields(c):return {(p["id"],s["category_id"],s["name"],v) for p in c["products"] for s in p["specifications"] for v in s["values"]}
    assert fields(args[0])<=fields(out)
    assert [(p["id"],p["members"]) for p in args[0]["products"]]==[(p["id"],p["members"]) for p in out["products"]]
    return out,report

class ConsensusRecoveryTests(unittest.TestCase):
    def test_text_and_numeric_positive(self):
        for d in (fixture(),fixture(Q,"180 g","182 g"),fixture(F,"brushed alloy","polished alloy")):
            out,r=run(d)
            self.assertEqual(r["memberships"],1)
            e=r["events"][0]
            self.assertEqual(e["value"],d[4])
            self.assertEqual(e["reference_groups"],[0,2,4,6])
            p=next(p for p in out["products"] if p["id"]==d[2])
            self.assertTrue(p["review_required"])
            self.assertTrue(any(c.get("selection_reason")=="cross_product_consensus" for c in p["conflicts"]))
            self.assertIn(d[2],next(f for f in out["filters"]["specification"] if f["name"]==d[3][1] and f["value"]==d[4])["canonical_ids"])

    def test_real_variation_veto(self):
        d=fixture()
        for i in d[1][1]:d[0][i]["specifications"][F[1]]=d[5]
        self.assertEqual(run(d)[1]["memberships"],0)

    def test_singletons_never_vote(self):
        d=fixture()
        d[1][:]=[[i] for i in range(8)]+[d[1][-1]]
        self.assertEqual(run(d)[1]["memberships"],0)

    def test_duplicate_configuration_not_votes(self):
        d=fixture()
        for i in range(8):d[0][i]["specifications"]["Configuration"]="128 GB"
        self.assertEqual(run(d)[1]["memberships"],0)

    def test_target_cannot_confirm_itself(self):
        d=fixture()
        # Only two independent matched references remain.
        d[1][:]=d[1][:2]+[[i] for i in range(4,8)]+[d[1][-1]]
        self.assertEqual(run(d)[1]["memberships"],0)

    def test_contrary_listing_and_identifier_veto(self):
        for suffix in (" matte coating"," - MATTE COATING"):
            d=fixture();d[0][-1]["title"]+=suffix
            self.assertEqual(run(d)[1]["memberships"],0)
        d=fixture(Q,"180 g","182 g");d[0][-1]["url_product"]+="-182-g"
        self.assertEqual(run(d)[1]["memberships"],0)
        self.assertEqual(run(fixture(F,"chip X12","chip X14"))[1]["memberships"],0)

    def test_no_publication_on_rejected_pair(self):
        d=fixture()
        def mutate(a):a[6][tuple(d[1][-1])]["status"]="hard_conflict"
        self.assertEqual(run(d,mutate)[1]["memberships"],0)

    def test_no_publication_on_derived_evidence(self):
        d=fixture()
        def mutate(a):a[1][-1]["attributes"][F]["present"][d[5]][0]["source"]="title"
        self.assertEqual(run(d,mutate)[1]["memberships"],0)

    def test_no_publication_on_ambiguous_family(self):
        d=fixture()
        def mutate(a):a[3]["signatures"][d[2]]["raw_confirmed"]=False
        self.assertEqual(run(d,mutate)[1]["memberships"],0)

    def test_cross_brand_references_do_not_vote(self):
        d=fixture()
        for i in range(8):
            d[0][i]["specifications"]["Brand"]="Othermaker"
            d[0][i]["title"]=d[0][i]["title"].replace("Vorelan","Othermaker")
        self.assertEqual(run(d)[1]["memberships"],0)

    def test_multivalue_and_existing_value_protected(self):
        d=fixture()
        self.assertEqual(run(d,lambda a:a[7].add(F))[1]["memberships"],0)
        def mutate(a):next(p for p in a[0]["products"] if p["id"]==d[2])["specifications"].append({"category_id":7,"name":F[1],"values":[d[5]]})
        self.assertEqual(run(d,mutate)[1]["memberships"],0)

    def test_isolation_and_order(self):
        d=fixture();a=run(d)[1]
        b=fixture();b[1][:]=[[i] for i in range(8)]+[b[1][-1]]
        self.assertEqual(run(b)[1]["memberships"],0)
        self.assertEqual(run(d)[1],a)
        d[1].reverse();self.assertEqual(run(d)[1],a)

if __name__=="__main__":unittest.main()
