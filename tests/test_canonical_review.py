"""Review and inheritance controls; fixtures are never loaded by matching."""
import copy
import unittest
from dedup_engine.catalog.canonical_review import project_review, select_value
from dedup_engine.catalog.specification_facets import project_specifications

F=(1,"mass")
M=(1,"features")
OTHER=(1,"material")
TRUE="__boolean_true__"

def fixture(values, *, extra=None):
    products=[]
    attributes={}
    def add(f,v,pid,source="original",raw=None,direction="present"):
        a=attributes.setdefault(f,{"present":{},"absent":{}})
        a[direction].setdefault(v,[]).append({"pid":pid,"source":source,"raw":v if raw is None else raw})
    for i,value in enumerate(values):
        specs={"Material":"steel"} if i==0 else {}
        if value is not None:
            specs["Mass"]=value
            add(F,value,i)
        products.append({"category_id":1,"store_id":i+1,"specifications":specs})
    add(OTHER,"steel",0)
    if extra:
        extra(add,products)
    members=list(range(len(products)))
    pending={f:sorted(a["present"]) for f,a in attributes.items()
             if f!=M and len(a["present"])>1}
    rec={"canonical_id":0,"members":members,"status":"merged" if len(members)>1 else "single",
         "attributes":attributes,"review_pending":pending}
    pairs={(a,b):{"status":"eligible","hard":[],"soft":[(F,values[a],values[b],2)] if values[a] and values[b] and values[a]!=values[b] else []}
           for a in members for b in members if a<b}
    public={"products":[{"id":0,"members":members}],"filters":{}}
    public,_=project_specifications(public,[rec],{M},{},products,boolean_true=TRUE)
    return public,[rec],products,pairs

def run(values,extra=None,modify=None):
    p,r,products,pairs=fixture(values,extra=extra)
    if modify:modify(r,products,pairs)
    before=copy.deepcopy((p,r,products,pairs))
    out,stats=project_review(p,r,products,{M},{},pairs,boolean_true=TRUE)
    assert (p,r,products,pairs)==before
    item=out["products"][0]
    fields={s["name"]:s["values"] for s in item["specifications"]}
    return item,fields,out["filters"]["specification"],stats

class ReviewTests(unittest.TestCase):
    def test_majority_restores_filter(self):
        i,f,facets,stats=run(["190 g","195 g","190 g",None])
        self.assertEqual(f["mass"],["190 g"])
        self.assertEqual(f["material"],["steel"])
        self.assertIn({"category_id":1,"name":"mass","value":"190 g","canonical_ids":[0]},facets)
        self.assertEqual(i["conflicts"][0]["store_votes"],{"190 g":2,"195 g":1})
        self.assertTrue(i["review_required"])
        self.assertIn("soft_conflict",i["review_tags"])
        self.assertEqual(stats["selected_fields"],1)
    def test_title_tie_break_literal_cross_store(self):
        pub, rec, rows, pairs = fixture(["brushed metal", "polished wood"])
        for i,row in enumerate(rows):
            row["title"]="Item K18 brushed metal"
            row["specifications"]["Model"]="K18"
        support={0:{F:{"brushed metal"}},1:{F:{"brushed metal"}}}
        before=copy.deepcopy((pub,rec,rows,pairs,support))
        out,stats=project_review(pub,rec,rows,{M},{},pairs,boolean_true=TRUE,title_support=support)
        item=out["products"][0]
        self.assertIn("canonical_value_title_tie_break",item["review_tags"])
        self.assertEqual(next(s["values"] for s in item["specifications"] if s["name"]=="mass"),["brushed metal"])
        self.assertEqual(stats["selection_cross_store_title_corroboration"],1)
        conflict=next(c for c in item["conflicts"] if c["field"]=="mass")
        self.assertEqual(conflict["store_votes"],{"brushed metal":1,"polished wood":1})
        self.assertEqual(len(conflict["title_witnesses"]),2)
        self.assertTrue(item["review_required"])
        self.assertEqual((pub,rec,rows,pairs,support),before)

    def test_title_tie_break_abstention_controls(self):
        for case in ("one_store","other_field","competing","numeric","inside_model","missing_model","negated","suffix","no_engine_evidence","not_soft","duplicate_phrase","raw_alias"):
            with self.subTest(case=case):
                values=["brushed metal","polished wood"] if case!="numeric" else ["190 g","195 g"]
                winner=values[0]
                pub,rec,rows,pairs=fixture(values)
                for row in rows:
                    row["title"]="Item K18 "+winner
                    row["specifications"]["Model"]="K18"
                support={i:{F:{winner}} for i in range(2)}
                if case=="one_store":support[1]={}
                elif case=="other_field":support[1][OTHER]={winner}
                elif case=="competing":support[1][F].add(values[1])
                elif case=="inside_model":
                    rows[1]["specifications"]["Model"]="K18 brushed metal"
                elif case=="missing_model":rows[1]["specifications"].pop("Model")
                elif case=="negated":rows[1]["title"]="Item K18 without brushed metal"
                elif case=="suffix":rows[1]["title"]="Item K18 brushed metal not included"
                elif case=="no_engine_evidence":support={}
                elif case=="not_soft":pairs[(0,1)]["soft"]=[]
                elif case=="duplicate_phrase":rows[1]["title"]="brushed metal K18 brushed metal"
                elif case=="raw_alias":rows[1]["title"]="Item K18 brushed alloy"
                out,stats=project_review(pub,rec,rows,{M},{},pairs,boolean_true=TRUE,title_support=support)
                self.assertNotIn("mass",{s["name"] for s in out["products"][0]["specifications"]})
                self.assertNotIn("selection_cross_store_title_corroboration",stats)
    def test_tie(self):
        i,f,_,_=run(["190 g","195 g"])
        self.assertNotIn("mass",f)
        self.assertIn("canonical_value_unresolved",i["review_tags"])
    def test_missing_inherits(self):
        i,f,_,_=run(["190 g",None,None])
        self.assertEqual(f["mass"],["190 g"])
        self.assertFalse(i["review_required"])
    def test_unconfirmed_soft(self):
        def change(r,p,pairs):pairs[(1,2)]["soft"]=[]
        i,f,_,_=run(["190 g","195 g","190 g"],modify=change)
        self.assertNotIn("mass",f)
        self.assertIn("canonical_value_unresolved",i["review_tags"])
    def test_no_vote_from_duplicate(self):
        def extra(add,p):
            for _ in range(5):add(F,"195 g",1)
        i,f,_,_=run(["190 g","195 g","190 g"],extra)
        self.assertEqual(f["mass"],["190 g"])
    def test_intra_offer_conflict(self):
        def extra(add,p):add(F,"195 g",0)
        i,f,_,_=run(["190 g","195 g","190 g"],extra)
        self.assertNotIn("mass",f)
    def test_inferred_only_competing(self):
        def extra(add,p):add(F,"300 g",2,source="title")
        i,f,_,_=run(["190 g","195 g",None],extra)
        self.assertNotIn("mass",f)
    def test_identity_not_promoted(self):
        def extra(add,p):
            add((1,"brand"),"a",0);add((1,"brand"),"b",1);add((1,"brand"),"a",2)
        i,f,_,_=run(["190 g","190 g","190 g"],extra)
        self.assertNotIn("brand",f)
    def test_multi_missing_inherits(self):
        def extra(add,p):
            for v in ("a","b"):add(M,v,0,"list","a; b")
        i,f,_,_=run(["190 g",None],extra)
        self.assertEqual(f["features"],["a","b"])
    def test_multi_partial_intersection(self):
        def extra(add,p):
            for v in ("a","b"):add(M,v,0,"list","a; b")
            for v in ("b","c"):add(M,v,1,"list","b; c")
        i,f,_,_=run(["190 g","190 g"],extra)
        self.assertEqual(f["features"],["b"])
        self.assertTrue(i["review_required"])
    def test_multi_nested_majority(self):
        def extra(add,p):
            for pid,vs in enumerate((("a","b","c"),("a","b"),("a","b","c"))):
                for v in vs:add(M,v,pid,"list","; ".join(vs))
        i,f,facets,stats=run(["190 g"]*3,extra)
        self.assertEqual(f["features"],["a","b","c"])
        self.assertIn("multi_value_inherited",i["review_tags"])
        self.assertEqual(stats["multi_values_added"],1)
    def test_multi_nested_minority(self):
        def extra(add,p):
            for pid,vs in enumerate((("a","b","c"),("a","b"),("a","b"))):
                for v in vs:add(M,v,pid,"list","; ".join(vs))
        i,f,_,_=run(["190 g"]*3,extra)
        self.assertEqual(f["features"],["a","b"])
    def test_multi_incomparable_abstains(self):
        def extra(add,p):
            for pid,vs in enumerate((("a","b","c"),("a","b","d"),("a","b","c"))):
                for v in vs:add(M,v,pid,"list","; ".join(vs))
        i,f,_,_=run(["190 g"]*3,extra)
        self.assertEqual(f["features"],["a","b"])
    def test_multi_explicit_negative_abstains(self):
        def extra(add,p):
            for pid,vs in enumerate((("a","b","c"),("a","b"),("a","b","c"))):
                for v in vs:add(M,v,pid,"list","; ".join(vs))
            add(M,"c",1,direction="absent")
        i,f,_,_=run(["190 g"]*3,extra)
        self.assertNotIn("c",f["features"])
    def test_hard_rejected_group(self):
        def change(r,p,pairs):pairs[(0,1)]["status"]="hard_conflict"
        with self.assertRaises(ValueError):run(["190 g","195 g"],modify=change)
    def test_external_hard_does_not_tag(self):
        p,r,products,pairs=fixture(["190 g"])
        products.append({"category_id":1,"store_id":2,"specifications":{}})
        p["products"].append({"id":1,"members":[1],"specifications":[]})
        r.append({"canonical_id":1,"members":[1],"status":"single","attributes":{},"review_pending":{}})
        pairs[(0,1)]={"status":"hard_conflict","hard":[(F,"190 g","195 g","variant")],"soft":[]}
        o,_=project_review(p,r,products,{M},{},pairs,boolean_true=TRUE)
        self.assertFalse(any(i["review_required"] for i in o["products"]))
    def test_polarity_no_selection(self):
        def extra(add,p):add(F,"190 g",1,direction="absent")
        i,f,_,_=run(["190 g","195 g","190 g"],extra)
        self.assertNotIn("mass",f)

if __name__=="__main__":unittest.main()
