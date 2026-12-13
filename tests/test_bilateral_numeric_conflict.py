"""Independent raw quantity conflict evidence; synthetic inputs only."""
import json
import unittest
from dedup_engine.matching.numeric_variant_guard import NumericVariantEvidence
from dedup_engine.normalization import text_hygiene

def offer(store, value, title=None, model="Q7", field="Capacity", extra=None, cat=1):
    attrs={field:value}
    if model is not None:attrs["Model"]=model
    if extra:attrs.update(extra)
    return {"title":title or f"Item {model or 'Q7'} {value}",
            "store_id":store,"category_id":cat,"specifications":json.dumps(attrs)}

def guard(a,b, *, field="capacity", aliases=None):
    rec=[]
    for pid,p in enumerate((a,b)):
        for k,v in json.loads(p["specifications"]).items():
            key=text_hygiene(k)
            if key=="model":continue
            rec.append({"pid":pid,"raw_name":k,"filter":(p["category_id"],(aliases or {}).get(key,key)),
                        "boolean":False,"is_list":False})
    return NumericVariantEvidence([a,b],rec,lambda k:None)

class Tests(unittest.TestCase):
    def test_bilateral_without_role(self):
        g=guard(offer(1,"20 kg"),offer(2,"25 kg"))
        self.assertFalse(g.roles)
        self.assertTrue(g.direct_conflicts(0,1))
        r={"status":"eligible","hard":[]}
        self.assertEqual(g.apply(0,1,r,include_learned=False)["status"],"hard_conflict")

    def test_equivalent_units(self):
        self.assertFalse(guard(offer(1,"2 kg"),offer(2,"2000 g")).direct_conflicts(0,1))

    def test_missing_title_evidence(self):
        self.assertFalse(guard(offer(1,"20 kg"),offer(2,"25 kg","Item Q7")).direct_conflicts(0,1))

    def test_unknown_model(self):
        self.assertFalse(guard(offer(1,"20 kg"),offer(2,"25 kg",model=None)).direct_conflicts(0,1))

    def test_different_original_fields(self):
        self.assertFalse(guard(offer(1,"20 kg"),offer(2,"25 kg",field="Mass"),aliases={"mass":"capacity"}).direct_conflicts(0,1))

    def test_same_quantity_in_two_fields(self):
        self.assertFalse(guard(offer(1,"20 kg",extra={"Mass":"20 kg"}),offer(2,"25 kg")).direct_conflicts(0,1))

    def test_noncomparable(self):
        self.assertFalse(guard(offer(1,"20 kg"),offer(2,"25 mm")).direct_conflicts(0,1))

    def test_scope(self):
        self.assertFalse(guard(offer(1,"20 kg"),offer(1,"25 kg")).direct_conflicts(0,1))
        self.assertFalse(guard(offer(1,"20 kg"),offer(2,"25 kg",cat=2)).direct_conflicts(0,1))

    def test_title_quantity_before_model(self):
        self.assertFalse(guard(offer(1,"20 kg","Item 20 kg Q7"),offer(2,"25 kg")).direct_conflicts(0,1))

    def test_ambiguous_compact_unit(self):
        self.assertFalse(guard(offer(1,"5G"),offer(2,"6G")).direct_conflicts(0,1))

    def test_already_rejected_not_rewritten(self):
        g=guard(offer(1,"20 kg"),offer(2,"25 kg"))
        r={"status":"hard_conflict","hard":[("earlier",)]}
        self.assertEqual(g.apply(0,1,r),r)
        self.assertEqual(len(r["hard"]),1)

if __name__=="__main__":unittest.main()
