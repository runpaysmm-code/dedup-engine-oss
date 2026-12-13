"""Controlled Brand-aligned fallback; explicit attributes only teach boundaries."""
import unittest
from dedup_engine.extraction.identity.model_tail_fallback import ModelTailSnapshot


def row(model, suffix, *, category=1, store=10, brand="arven", original=True):
    attrs={"finish":suffix}
    if original:
        attrs["model"]=model
    r={"title":f"{brand} {model} {suffix}","category":category,"store":store,"attrs":attrs}
    fields={"brand":(None,False),"model":(model if original else None,False)}
    obs={"brand_status":"BRAND_CANDIDATE","brand_candidate":brand}
    decision={"brand_candidate":brand}
    return (r,fields),obs,decision


class ModelTailTests(unittest.TestCase):
    def snapshot(self,*rows):
        a,o,d=zip(*rows)
        return ModelTailSnapshot(a,o,d)

    def propose(self,snap,item,brand="arven"):
        (r,f),o,d=item
        return snap.propose(r,f,o,brand)

    def test_complete_tail_new_model(self):
        snap=self.snapshot(row("series r1","gray"),row("series r2","white"))
        self.assertEqual(self.propose(snap,row("series r3","gold",original=False)),
                         ("series r3","learned_attribute_tail_boundary"))

    def test_no_brand_conflict_and_scope(self):
        snap=self.snapshot(row("series r1","gray"),row("series r2","white"))
        item=row("series r3","gold",original=False)
        self.assertIsNone(self.propose(snap,item,None)[0])
        self.assertIsNone(self.propose(snap,item,"different")[0])
        self.assertIsNone(self.propose(snap,row("series r3","gold",original=False,store=20))[0])
        self.assertIsNone(self.propose(snap,row("series r3","gold",original=False,category=2))[0])
        item[1]["brand_status"]="BRAND_CONFLICT"
        self.assertIsNone(self.propose(snap,item)[0])

    def test_no_partial_suffix_or_repeated_brand(self):
        snap=self.snapshot(row("series r1","gray"),row("series r2","white"))
        item=row("series r3","gold",original=False)
        item[0][0]["title"]+=" cover"
        self.assertIsNone(self.propose(snap,item)[0])
        item=row("series r3","gold",original=False)
        item[0][0]["title"]="arven "+item[0][0]["title"]
        self.assertIsNone(self.propose(snap,item)[0])

    def test_protect_existing_model_and_role_inside_model(self):
        snap=self.snapshot(row("series r1","gray"),row("series r2","white"),row("series r3 gold","blue"))
        self.assertIsNone(self.propose(snap,row("series r3","gold",original=False))[0])
        blocked=self.snapshot(row("series r1","gray"),row("series r2","white"),row("series gray","gray"))
        self.assertIsNone(self.propose(blocked,row("series r3","gold",original=False))[0])

    def test_numeric_slash_boundary_and_partial_suffix(self):
        def numeric(model, ram, storage, color, original=True):
            item=row(model,color,original=original)
            r=item[0][0]
            r["title"]=f"arven {model} {ram}/{storage}GB {color}"
            r["attrs"].update({"memory":f"{ram} GB","capacity":f"{storage} GB"})
            return item
        snap=self.snapshot(numeric("series r1",8,128,"gray"),
                           numeric("series r2",12,256,"white"))
        item=numeric("series r3",16,512,"gold",False)
        self.assertEqual(self.propose(snap,item)[0],"series r3")
        item[0][0]["title"]+=" unobserved"
        self.assertIsNone(self.propose(snap,item)[0])

    def test_two_distinct_anchors_and_job_isolation(self):
        a=row("series r1","gray")
        weak=self.snapshot(a,a)
        item=row("series r3","gold",original=False)
        self.assertIsNone(self.propose(weak,item)[0])
        strong=self.snapshot(a,row("series r2","white"))
        self.assertEqual(self.propose(strong,item)[0],"series r3")
        self.assertIsNone(self.propose(self.snapshot(a),item)[0])
        self.assertEqual(self.propose(strong,item)[0],"series r3")


if __name__=="__main__":
    unittest.main()
