"""Controls for research-only URL detail aliases."""
import copy
import unittest

from dedup_engine.catalog.global_value_recovery import project_global_values
from dedup_engine.learning.exact_family_values import ExactFamilyValues
from dedup_engine.learning.url_value_aliases import URLValueAliases, quantity_tail


D,G=(1,"detail"),(1,"general")
A,B=("source",),("target",)


def fixture():
    products=[];raw={};signatures={};categories={};stores={};canonical=[]
    def add(family,store,detail,general,slug,capacity,ram=12):
        p=len(products)
        title=f"Maker {'Source' if family==A else 'Target'} {detail}"
        attrs={"Memory":f"{ram} GB","Capacity":f"{capacity} GB"}
        values={(1,"memory"):{f"{ram} gb"},(1,"capacity"):{f"{capacity} gb"}}
        if general:
            attrs.update({"Detail":detail,"General":general})
            values.update({D:{detail},G:{general}})
        products.append({"title":title,"url_product":"https://shop.example/"+slug,
                         "category_id":1,"store_id":store,"specifications":attrs})
        raw[p]=values;categories[p]=1;stores[p]=store
        signatures[p]={"known":True,"anchor":family,"raw_confirmed":bool(general)}
        canonical.append({"canonical_id":p,"members":[p]})
    add(A,1,"ocean blue","blue","source-12512-navy",512)
    add(A,1,"ocean blue","blue","source-12256-navy",256)
    add(A,1,"stone gray","gray","source-12512-stone-gray",512)
    add(B,1,"ocean blue","blue","target-8256-ocean-blue",256,8)
    add(B,1,"ocean blue","blue","target-8512-ocean-blue",512,8)
    add(B,2,"navy",None,"target-8-256gb-navy",256,8)
    return products,raw,signatures,categories,stores,canonical


def build(data):
    products,raw,sig,cat,stores,groups=data
    exact=ExactFamilyValues(raw,sig,{(D,G)},cat,stores,groups)
    return URLValueAliases(products,raw,sig,{(D,G)},cat,stores,groups,exact)


class URLAliasTests(unittest.TestCase):
    def test_bilateral_role_and_independent_family(self):
        data=fixture()
        snapshot=build(data)
        self.assertEqual(snapshot.propose(5,D,G,"navy",B),"blue")
        self.assertEqual([o.offer for o in snapshot.aliases[D,G,("navy",)]],[0,1])
        self.assertIsNone(snapshot.propose(5,D,G,"navy",A))
        self.assertIsNone(snapshot.propose(5,D,G,"navy case",B))

    def test_additive_projection_and_provenance(self):
        products,raw,sig,cat,stores,groups=fixture()
        products[5]["title"]="Maker Target 8/256GB navy"
        for c in groups:
            c["attributes"]={}
        public={"products":[{"id":i,"members":[i],"specifications":[
            {"category_id":1,"name":"general","values":sorted(raw[i][G])}
            ] if G in raw[i] else []} for i in raw],
            "filters":{"specification":[
                {"category_id":1,"name":"general","value":"blue","canonical_ids":[0,1,3,4]},
                {"category_id":1,"name":"general","value":"gray","canonical_ids":[2]}]}}
        state={"raw":raw,"signatures":sig,"relations":{(D,G)},"vocabulary":{},
               "original":{"tails":{5:{"fragment":"navy"}}}}
        before=copy.deepcopy((public,state,products,groups))
        def rank(f,q,targets):
            return sorted(((1. if q==v else .1,v,q) for v in targets),reverse=True)
        baseline,_,_=project_global_values(public,groups,products,state,cat,stores,rank)
        self.assertEqual(baseline,public)
        out,counts,review=project_global_values(public,groups,products,state,cat,stores,rank,
                                                url_alias_roles=True)
        self.assertEqual(out["products"][:5],public["products"][:5])
        self.assertEqual(out["products"][5]["specifications"],
                         [{"category_id":1,"name":"general","values":["blue"]}])
        self.assertEqual(out["filters"]["specification"][0]["canonical_ids"],[0,1,3,4,5])
        self.assertEqual(counts["new_memberships"],1)
        evidence=review[0]["offer_evidence"][0]["url_alias_evidence"][0]
        self.assertEqual(evidence["alias_source_offer_ids"],[0,1])
        self.assertEqual(evidence["family_reference_offer_ids"],[3,4])
        self.assertEqual((public,state,products,groups),before)

    def test_masked_novel_category_and_three_store_evidence(self):
        # Independent synthetic domain and vocabulary. Withhold target labels
        # before constructing either learner; the labels are evaluator-only.
        d,g=(7,"surface detail"),(7,"surface class")
        products=[]; raw={}; sig={}; cat={}; stores={}; groups=[]
        def add(family,store,detail,general,alias,width,depth,title_detail=None):
            i=len(products)
            attrs={"Width":f"{width} mm","Depth":f"{depth} mm",
                   "Surface Detail":detail,"Surface Class":general}
            products.append({"title":f"Maker {family} {title_detail or detail}",
                             "category_id":7,"store_id":store,
                             "url_product":f"https://shop.example/{family}-{width}-{depth}-{alias}",
                             "specifications":attrs})
            raw[i]={(7,"width"):{f"{width} mm"},(7,"depth"):{f"{depth} mm"},
                    d:{detail},g:{general}}
            sig[i]={"known":True,"anchor":(family,),"raw_confirmed":True}
            cat[i]=7; stores[i]=store; groups.append({"canonical_id":i,"members":[i]})
        add("source",1,"brushed alloy","metal","satin",40,60)
        add("source",1,"brushed alloy","metal","satin",40,80)
        add("source",1,"grain texture","wood","grain-texture",40,60)
        add("target",2,"brushed alloy","metal","brushed-alloy",50,70)
        add("target",2,"brushed alloy","metal","brushed-alloy",50,90)
        add("target",3,"satin","metal","satin",50,70,title_detail="satin")
        expected=next(iter(raw[5].pop(g)))
        raw[5].pop(d)
        products[5]["specifications"].pop("Surface Detail")
        products[5]["specifications"].pop("Surface Class")
        def learn():
            exact=ExactFamilyValues(raw,sig,{(d,g)},cat,stores,groups)
            return URLValueAliases(products,raw,sig,{(d,g)},cat,stores,groups,exact)
        frozen=copy.deepcopy((products,raw,sig,cat,stores,groups))
        result=learn().propose_details(5,d,g,"satin",("target",))
        self.assertIsNotNone(result)
        self.assertEqual(result["value"],expected)
        self.assertEqual(result["alias_source_offer_ids"],[0,1])
        self.assertEqual(result["family_reference_offer_ids"],[3,4])
        self.assertEqual((products,raw,sig,cat,stores,groups),frozen)
        # Reordering groups must not change results; matching IDs stay fixed.
        groups.reverse()
        self.assertEqual(learn().propose_details(5,d,g,"satin",("target",)),result)
        # A contradictory explicitly observed alias in another family vetoes
        # the learned mapping rather than acting as another positive vote.
        add("other",4,"satin","wood","satin",30,60)
        self.assertIsNone(learn().propose(5,d,g,"satin",("target",)))

    def test_duplicate_configuration_does_not_count(self):
        data=fixture()
        data[0][1]["url_product"]="https://shop.example/source-12512-navy"
        data[0][1]["specifications"]["Capacity"]="512 GB"
        data[1][1][1,"capacity"]={"512 gb"}
        self.assertIsNone(build(data).propose(5,D,G,"navy",B))

    def test_no_sibling_contrast(self):
        data=fixture()
        data[1][2].pop(D)
        data[1][2].pop(G)
        self.assertIsNone(build(data).propose(5,D,G,"navy",B))

    def test_target_family_needs_distinct_raw_configurations(self):
        data=fixture()
        data[1][4].pop(D)
        data[1][4].pop(G)
        self.assertIsNone(build(data).propose(5,D,G,"navy",B))

    def test_conflict_and_explicit_target_abstain(self):
        for field,value in ((G,{"gray"}),(D,{"stone gray"}),(G,{"blue","gray"})):
            data=fixture()
            data[1][1][field]=value
            self.assertIsNone(build(data).propose(5,D,G,"navy",B))
        data=fixture()
        data[1][5][G]={"gray"}
        self.assertIsNone(build(data).propose(5,D,G,"navy",B))

    def test_title_and_url_role_must_agree(self):
        for title,url in (
            ("Maker Target navy accessory","target-8-256gb-navy"),
            ("Maker Target navy","target-8-256gb-navy-accessory"),
            ("Maker Target navy","target-8-256gb-not-navy"),
            ("Maker Target navy","target-8-999gb-navy"),
            ("Maker Target navy","target-navy"),
            ("Maker Target navy","target-8-256gb-gray"),
        ):
            data=fixture()
            data[0][5]["title"]=title
            data[0][5]["url_product"]="https://shop.example/"+url
            self.assertIsNone(build(data).propose(5,D,G,"navy",B))

    def test_scope_isolation_and_state_release(self):
        data=fixture(); first=copy.deepcopy(data)
        h=build(data)
        self.assertEqual(data,first)
        self.assertIsNone(h.propose(5,(2,"detail"),(2,"general"),"navy",B))
        self.assertEqual(h.propose(5,D,G,"navy",B),"blue")
        data2=fixture();data2[1][1].pop(G)
        self.assertIsNone(build(data2).propose(5,D,G,"navy",B))
        self.assertEqual(build(data).propose(5,D,G,"navy",B),"blue")
        self.assertEqual(data,first)

    def test_ambiguous_numeric_witness(self):
        row={"url_product":"https://shop.example/item-12512-navy",
             "attrs":{"Memory":"12 GB","Capacity":"512 GB","Other":"12 GB"}}
        self.assertIsNone(quantity_tail(row))

    def test_provisional_family_and_same_store_abstain(self):
        data=fixture();data[2][5]["boundary_provisional"]=True
        self.assertIsNone(build(data).propose(5,D,G,"navy",B))
        data=fixture();data[4][5]=1
        self.assertIsNone(build(data).propose(5,D,G,"navy",B))

