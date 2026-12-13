"""Controls for contextual numeric role evidence."""
import unittest
from types import SimpleNamespace
from dedup_engine.learning.same_field_order import permutation
from dedup_engine.learning.numeric_structure import supported_order, explicit_order_ok, format_key, explicit_permutation_ok, learn_numeric_structure
from dedup_engine.matching.numeric_structure import build_numeric_postprocessor


class NumericStructureTests(unittest.TestCase):
    def test_independent_families_and_order(self):
        form = (("list", 3), (("scalar",),)*3)
        order = ("length", "depth", "width")
        rows = [(("series", str(i)), order, form, i, i+10) for i in range(5)]
        self.assertTrue(supported_order(rows, ("series", "0"), form, order))
        self.assertFalse(supported_order(rows, ("series", "0"), form, tuple(reversed(order))))
        self.assertFalse(supported_order(rows[:2], ("series", "0"), form, order))
        self.assertFalse(supported_order(rows+[(("series","5"), tuple(reversed(order)),form,5,15)], ("series","0"), form, order))

    def test_nested_family_shapes_preserve_unanimity(self):
        form=(("list",3),(("scalar",),)*3)
        order=("length","depth","width")
        reverse=tuple(reversed(order))
        families=[("series","a1"),("series","a2","wide"),("series","a3","max"),
                  ("series","a3","max"),("series","a2","wide")]
        rows=[(f,order,form,i,i+10) for i,f in enumerate(families)]
        rows.append((("series","b1"),reverse,form,20,30))
        self.assertTrue(supported_order(rows,("series","a4","small"),form,order))
        self.assertFalse(supported_order(rows,("series","b2"),form,order))
        rows.append((("series","a5"),reverse,form,21,31))
        self.assertFalse(supported_order(rows,("series","a4","small"),form,order))

    def test_explicit_axes_and_raw_format(self):
        self.assertTrue(explicit_order_ok("size (length × width × depth)", ("length (mm)","width (mm)","depth (mm)")))
        self.assertFalse(explicit_order_ok("size (length × width × depth)", ("width (mm)","length (mm)","depth (mm)")))
        self.assertIsNone(explicit_order_ok("size", ("length", "width")))
        self.assertEqual(format_key("12 mm; 5 mm; 8 mm"), ("list",3))
        self.assertEqual(format_key("12 x 5 x 8 mm"), ("compound",3))

    def fixture(self):
        domain = (("length","1"),)
        key = ("relation",)
        form = (("list",3), (("scalar",),)*3)
        fields = ("depth","length","width")
        order = ("length","depth","width")
        products = [{"category_id":1,"store_id":10},{"category_id":1,"store_id":20}]
        rel = SimpleNamespace(source=("1","10","size",domain,3), target_store="20", fields=fields)
        snap = SimpleNamespace(
            relations={key:rel},
            signatures={0:("series","0"),1:("series","0")},
            field_map={(0,"size"):(1,"size"),**{(1,f):(1,f) for f in fields}},
            offers={("1","10",0):{"size":(domain,(12,5,8))},
                    ("1","20",1):{"length":(domain,(12,)),"depth":(domain,(5,)),"width":(domain,(8,))}},
            formats={(0,"size"):("list",3),**{(1,f):("scalar",) for f in fields}},
            rules={key:tuple((("series",str(i)),order,form,i,i+10) for i in range(5))},
            populations={"1":100},frequency={(key,(5,8,12)):2})
        result = dict(status="eligible",hard=[],matched=[],positive=10.,penalty=1.,score=9.,ratio=10/11)
        return snap,products,result

    def test_score_without_mutating_values(self):
        snap,products,result = self.fixture()
        post,events,counts = build_numeric_postprocessor(snap,products,3.)
        new = post(0,1,result)
        self.assertEqual(new["score"],12.)
        self.assertEqual(new["numeric_structure_points"],3.)
        self.assertEqual(new["matched"],[])
        self.assertEqual(result["score"],9.)
        self.assertEqual(len(events),1)

    def test_protect_hard_unknown_and_wrong_order(self):
        snap,products,result = self.fixture()
        post,_,_ = build_numeric_postprocessor(snap,products,3.)
        for status in ("hard_conflict","variant_unresolved","insufficient_idf"):
            r=dict(result,status=status)
            self.assertIs(post(0,1,r),r)
        snap.offers["1","20",1]["length"],snap.offers["1","20",1]["width"]=snap.offers["1","20",1]["width"],snap.offers["1","20",1]["length"]
        self.assertIs(post(0,1,result),result)

    def test_no_double_score(self):
        snap,products,result = self.fixture()
        result["matched"]=[((1,"depth"),["5"],2.)]
        post,_,_=build_numeric_postprocessor(snap,products,3.)
        self.assertIs(post(0,1,result),result)
        result["matched"]=[]
        result["description_compatibility_fields"]=((1,"depth"),)
        self.assertIs(post(0,1,result),result)


    def same_field_fixture(self, conflicting=False):
        products,records,signatures,pairs=[],[],{},[]
        for i in range(6):
            values=(12+i,35+i,7+i)
            left=" x ".join(map(str,values))+" mm"
            order=(2,0,1) if not (conflicting and i==4) else (1,2,0)
            right=" x ".join(str(values[j]) for j in order)+" mm"
            for store,value in ((10,left),(20,right)):
                pid=len(products)
                products.append({"category_id":1,"store_id":store,"specifications":{"size":value}})
                records.append({"pid":pid,"raw_name":"size","filter":(1,"size"),"boolean":False})
                signatures[pid]={"known":True,"anchor":("family",str(i))}
            if i<5:
                pairs.append((2*i,2*i+1))
        snapshot=learn_numeric_structure(products,records,signatures,pairs)
        result=dict(status="eligible",hard=[],matched=[],soft=[((1,"size"),"old","new",1.)],
                    positive=10.,penalty=1.,score=9.,ratio=10/11)
        return snapshot,products,result

    def test_learn_same_field_real_parser_and_holdout_family(self):
        snap,products,result=self.same_field_fixture()
        self.assertEqual(len(snap.same_field.rules),1)
        self.assertEqual(len(next(iter(snap.same_field.rules.values()))),5)
        post,events,counts=build_numeric_postprocessor(snap,products,3.)
        new=post(10,11,result)
        self.assertGreater(new["score"],result["score"])
        self.assertEqual(new["soft"],result["soft"])
        self.assertEqual(new["matched"],result["matched"])
        self.assertEqual(next(iter(events.values()))["kind"],"same_field_permutation")
        self.assertEqual(new,post(11,10,result))
        self.assertEqual(len(events),1)
        self.assertEqual(result["score"],9.)

    def test_conflicting_order_rejected_and_axes_guard(self):
        snap,products,result=self.same_field_fixture(conflicting=True)
        post,events,counts=build_numeric_postprocessor(snap,products,3.)
        self.assertIs(post(10,11,result),result)
        self.assertEqual(events,{})
        self.assertIsNone(permutation((1,1,2),(1,2,1)))
        self.assertIsNone(permutation((1,2,3),(1,2,4)))
        self.assertTrue(explicit_permutation_ok("size (length × width × depth)",
                       "size (depth × length × width)",(2,0,1)))
        self.assertFalse(explicit_permutation_ok("size (length × width × depth)",
                       "size (depth × length × width)",(1,0,2)))
        self.assertFalse(explicit_permutation_ok("size (length × length × depth)",
                       "size (depth × length × width)",(2,0,1)))
        self.assertFalse(explicit_permutation_ok("size (length × width × depth)","size",(2,0,1)))

    def test_alternative_compound_and_existing_soft_block_cross_field(self):
        snap,products,result=self.fixture()
        post,_,_=build_numeric_postprocessor(snap,products,3.)
        target=snap.offers["1","20",1]
        target["other"]=(target["length"][0],(12,5,8))
        self.assertIs(post(0,1,result),result)
        del target["other"]
        result["soft"]=[((1,"depth"),"5","8",1.)]
        self.assertIs(post(0,1,result),result)


if __name__ == "__main__":
    unittest.main()
