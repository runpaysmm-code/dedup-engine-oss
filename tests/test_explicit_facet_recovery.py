"""Evaluator-only fixtures for additive explicit facet recovery."""
import copy
import unittest
from dedup_engine.catalog.explicit_facet_recovery import recover
from dedup_engine.catalog.specification_facets import project_specifications

F=(1,"connector types")
Q=(1,"ordered measurements")
OTHER=(1,"finish")
TRUE="__boolean_true__"

def dataset():
    rows=[];records=[]
    def add(f, entries, pending=False):
        ids=[];present={};absent={}
        for store,attrs,values in entries:
            i=len(rows);ids.append(i)
            rows.append({"category_id":1,"store_id":store,"specifications":attrs})
            for v,source,raw,negative in values:
                (absent if negative else present).setdefault(v,[]).append(
                    {"pid":i,"source":source,"raw":raw})
        rec={"canonical_id":ids[0],"members":ids,
             "attributes":{f:{"present":present,"absent":absent}},
             "review_pending":{f:list(present)} if pending else {}}
        records.append(rec)
        return rec
    def boolean(store,positive=True):
        text="yes" if positive else "no"
        return store,{"Optical":text},[("optical","boolean_mapping",text,not positive)]
    def direct(store,extra=""):
        value="Optical"+extra
        return (store,{"Connector types":value},[("optical","list" if extra else "original",value,False)]
                +([("copper","list",value,False)] if extra else []))
    add(F,[boolean(1),direct(2,", Copper")])
    add(F,[boolean(1),direct(2)])
    target_bool=add(F,[boolean(1)])
    def seq(a,b,unit="px",reverse=False,form="list"):
        explicit=f"{a} {unit}; {b} {unit}" if form=="list" else f"{a}x{b} {unit}"
        v=[(f"{a} {unit}","list",explicit,False),(f"{b} {unit}","list",explicit,False)] if form=="list" else [(explicit,"original",explicit,False)]
        bare=f"{b}x{a}" if reverse else f"{a}x{b}"
        return add(Q,[(1,{"Ordered measurements":explicit},v),
                      (2,{"Ordered measurements":bare},[(bare,"original",bare,False)])])
    seq(11,22);seq(33,44)
    target_seq=seq(55,66)
    add(Q,[(2,{"Ordered measurements":"55x66"},[("55x66","original","55x66",False)])])
    # Include an original unrelated field in the target.
    i=target_bool["members"][0]
    rows[i]["specifications"]["Finish"]="polished"
    target_bool["attributes"][OTHER]={"present":{"polished":[{"pid":i,"source":"original","raw":"polished"}]},"absent":{}}
    return rows,records,target_bool["canonical_id"],target_seq["canonical_id"],add,seq,boolean,direct

def run(data):
    rows,records,*_=data
    public={"products":[{"id":r["canonical_id"],"members":r["members"]} for r in records],"filters":{}}
    public,_=project_specifications(public,records,{F,Q},{},rows,boolean_true=TRUE)
    before=copy.deepcopy((public,records,rows))
    out,counts,events=recover(public,records,rows,{F,Q},{})
    assert (public,records,rows)==before
    assert [(p["id"],p["members"]) for p in out["products"]]==[(p["id"],p["members"]) for p in public["products"]]
    def fields(c):return {(p["id"],s["category_id"],s["name"],v) for p in c["products"] for s in p["specifications"] for v in s["values"]}
    assert fields(public)<=fields(out)
    return out,counts,events,fields(out)

class ExplicitFacetTests(unittest.TestCase):
    def test_both_methods_add_only_and_keep_original(self):
        d=dataset();out,counts,events,fields=run(d)
        self.assertIn((d[2],*F,"optical"),fields)
        self.assertIn((d[3],*Q,"55x66"),fields)
        self.assertIn((d[2],*OTHER,"polished"),fields)
        self.assertEqual(counts["memberships"],2)
        self.assertEqual(len(events),2)

    def test_boolean_reference_not_created_by_derived_evidence(self):
        d=dataset();d[1][1]["attributes"][F]["present"]["optical"][-1]["source"]="title"
        self.assertNotIn((d[2],*F,"optical"),run(d)[3])

    def test_boolean_ambiguous_raw_and_negation(self):
        for vals in (["yes","no"],["no"],["unknown"]):
            d=dataset();i=d[2];d[0][i]["specifications"]=[{"name":"Optical","value":v} for v in vals]
            self.assertNotIn((i,*F,"optical"),run(d)[3])

    def test_boolean_existing_destination_raw_veto(self):
        d=dataset();d[0][d[2]]["specifications"]["Connector types"]="copper"
        self.assertNotIn((d[2],*F,"optical"),run(d)[3])

    def test_boolean_cross_field_ambiguity(self):
        d=dataset();d[4](OTHER,[(2,{"Finish":"optical"},[("optical","original","optical",False)])])
        self.assertNotIn((d[2],*F,"optical"),run(d)[3])

    def test_boolean_explicit_negative_reference_veto(self):
        d=dataset();d[4](F,[d[6](1,False),d[7](2)])
        self.assertNotIn((d[2],*F,"optical"),run(d)[3])

    def test_missing_list_member_not_explicit_negative(self):
        d=dataset();d[4](F,[d[6](1), (2,{"Connector types":"copper"},[("copper","original","copper",False)])])
        self.assertIn((d[2],*F,"optical"),run(d)[3])

    def test_sequence_reversed_order_abstains(self):
        d=dataset();r=next(r for r in d[1] if r["canonical_id"]==d[3]);i=r["members"][1]
        d[0][i]["specifications"]["Ordered measurements"]="66x55"
        es=r["attributes"][Q]["present"];es.pop("55x66");es["66x55"]=[{"pid":i,"source":"original","raw":"66x55"}]
        self.assertNotIn((d[3],*Q,"55x66"),run(d)[3])
        self.assertNotIn((d[3],*Q,"66x55"),run(d)[3])

    def test_sequence_same_shape_repeats_do_not_calibrate(self):
        d=dataset()
        # Remove one independent reference group's field evidence.
        d[1][4]["attributes"]={}
        self.assertNotIn((d[3],*Q,"55x66"),run(d)[3])

    def test_sequence_ambiguous_unit_scope(self):
        d=dataset();d[5](77,88,unit="mm")
        self.assertNotIn((d[3],*Q,"55x66"),run(d)[3])

    def test_sequence_pending_and_inferred_veto(self):
        for mode in ("pending","inferred","duplicate"):
            d=dataset();r=next(r for r in d[1] if r["canonical_id"]==d[3])
            if mode=="pending":r["review_pending"][Q]=["conflict"]
            elif mode=="inferred":r["attributes"][Q]["present"]["55x66"][0]["source"]="title"
            else:
                i=r["members"][0];v=d[0][i]["specifications"]["Ordered measurements"]
                d[0][i]["specifications"]=[{"name":"Ordered measurements","value":v},{"name":"Ordered measurements","value":"99 px; 100 px"}]
            self.assertNotIn((d[3],*Q,"55x66"),run(d)[3])

    def test_job_isolation_and_no_order_dependence(self):
        d=dataset();a=run(d)[3];b=dataset();b[1][1]["attributes"]={}
        self.assertNotIn((b[2],*F,"optical"),run(b)[3])
        self.assertEqual(run(d)[3],a)
        d[1].reverse()
        self.assertEqual(run(d)[3],a)

if __name__=="__main__":unittest.main()
