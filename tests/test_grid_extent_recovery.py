"""Controls for the orientation-neutral pixel-grid facet candidate."""
import copy
import unittest
from decimal import Decimal
from dedup_engine.catalog.grid_extent_recovery import recover,geometry
from dedup_engine.catalog.specification_facets import project_specifications

F=(7,"raster extent")
TRUE="__boolean_true__"

def fixture(field=F,unit="px"):
    rows=[];records=[]
    def add(a,b,size,density,reverse=False):
        i=len(rows);j=i+1
        explicit=f"{a}x{b} {unit}"
        bare=f"{b}x{a}" if reverse else f"{a}x{b}"
        rows.extend([{"category_id":7,"store_id":1,"specifications":{field[1]:explicit,"Diagonal (inch)":size}},
                     {"category_id":7,"store_id":2,"specifications":{field[1]:bare,"Diagonal (inch)":size,"Density (ppi)":density}}])
        records.append({"canonical_id":i,"members":[i,j],"attributes":{field:{"present":{
            explicit:[{"pid":i,"source":"original","raw":explicit}],
            bare:[{"pid":j,"source":"original","raw":bare}]},"absent":{}}},"review_pending":{}})
        return i
    add(300,400,"5","100")
    add(600,800,"5","200")
    target=add(900,1200,"5","300",True)
    i=len(rows)
    rows.append({"category_id":7,"store_id":2,"specifications":{field[1]:"1200x900"}})
    records.append({"canonical_id":i,"members":[i],"attributes":{field:{"present":{"1200x900":[{"pid":i,"source":"original","raw":"1200x900"}]},"absent":{}}},"review_pending":{}})
    return rows,records,target,field

def run(data):
    rows,records,target,f=data
    public={"products":[{"id":r["canonical_id"],"members":r["members"]} for r in records],"filters":{}}
    public,_=project_specifications(public,records,{f},{},rows,boolean_true=TRUE)
    # The fixture deliberately simulates the same missing-field outcome as
    # the original engine, not a claim that the synthetic matching is real.
    for p in public["products"]:
        if p["id"]==target:
            p["specifications"]=[]
    for entry in public["filters"]["specification"]:
        entry["canonical_ids"]=[i for i in entry["canonical_ids"] if i!=target]
    public["filters"]["specification"]=[e for e in public["filters"]["specification"] if e["canonical_ids"]]
    before=copy.deepcopy((public,records,rows))
    out,report=recover(public,records,rows,{f},{})
    assert (public,records,rows)==before
    return out,report

class GridExtentTests(unittest.TestCase):
    def test_additive_original_label(self):
        d=fixture();out,r=run(d)
        self.assertEqual(len(r["candidate_grid_shapes"]),1)
        self.assertEqual(r["candidate_grid_shapes"][0]["value"],"1200x900")
        self.assertEqual(r["candidate_grid_shapes"][0]["reference_distinct_shapes"],2)
        self.assertEqual(next(p for p in out["products"] if p["id"]==d[2])["specifications"][0]["values"],["1200x900"])
        self.assertIn(d[2],next(f for f in out["filters"]["specification"] if f["value"]=="1200x900")["canonical_ids"])

    def test_physical_lengths_and_explicit_axes_veto(self):
        for d in (fixture(unit="mm"),fixture(field=(7,"raster (width x height)")),fixture(field=(7,"width x height"))):
            self.assertEqual(run(d)[1]["candidate_grid_shapes"],[])

    def test_density_contradiction_and_duplicate_veto(self):
        for values in ("100","unknown","300 ppi"):
            d=fixture()
            if values=="300 ppi":
                d[0][d[2]]["specifications"]["Density (ppi)"]="100"
            else:
                d[0][d[2]+1]["specifications"]["Density (ppi)"]=values
            self.assertEqual(run(d)[1]["candidate_grid_shapes"],[])
        d=fixture();d[0][d[2]]["specifications"].update({"Density (ppi)":"300","Second (ppi)":"100"})
        self.assertEqual(run(d)[1]["candidate_grid_shapes"],[])

    def test_missing_or_different_diagonal(self):
        for value in (None,"5.1"):
            d=fixture();r=d[0][d[2]]["specifications"]
            if value is None:r.pop("Diagonal (inch)")
            else:r["Diagonal (inch)"]=value
            self.assertEqual(run(d)[1]["candidate_grid_shapes"],[])

    def test_same_area_not_same_grid(self):
        d=fixture();i=d[2];f=d[3]
        d[0][i]["specifications"][f[1]]="600x1800 px"
        a=d[1][2]["attributes"][f]["present"]
        a.pop("900x1200 px")
        a["600x1800 px"]=[{"pid":i,"source":"original","raw":"600x1800 px"}]
        self.assertEqual(run(d)[1]["candidate_grid_shapes"],[])

    def test_missing_independent_reference(self):
        d=fixture();d[1][0]["attributes"]={}
        self.assertEqual(run(d)[1]["candidate_grid_shapes"],[])

    def test_ambiguous_display_label(self):
        d=fixture();rows,records,target,f=d
        i=len(rows);rows.append({"category_id":7,"store_id":2,"specifications":{f[1]:"900x1200"}})
        records.append({"canonical_id":i,"members":[i],"attributes":{f:{"present":{"900x1200":[{"pid":i,"source":"original","raw":"900x1200"}]},"absent":{}}},"review_pending":{}})
        self.assertEqual(run(d)[1]["candidate_grid_shapes"],[])

    def test_conflict_inferred_and_unknown_store(self):
        for mode in ("conflict","inferred","store"):
            d=fixture();i=d[2];f=d[3]
            if mode=="conflict":d[1][2]["review_pending"][f]=["unknown"]
            elif mode=="inferred":d[1][2]["attributes"][f]["present"]["900x1200 px"][0]["source"]="title"
            else:d[0][i]["store_id"]=None
            self.assertEqual(run(d)[1]["candidate_grid_shapes"],[])

    def test_cross_category_witness_veto(self):
        d=fixture();d[0][d[2]]["category_id"]=8
        from dedup_engine.catalog.grid_extent_recovery import witness, _raw
        self.assertIsNone(witness(d[1][2],d[3],d[0],_raw(d[0]),{}))
        with self.assertRaises(ValueError):
            run(d)

    def test_job_isolation_and_order(self):
        d=fixture();a=run(d)[1]
        b=fixture();b[1][0]["attributes"]={}
        self.assertFalse(run(b)[1]["candidate_grid_shapes"])
        self.assertEqual(run(d)[1],a)
        d[1].reverse()
        self.assertEqual(run(d)[1],a)

if __name__=="__main__":unittest.main()
