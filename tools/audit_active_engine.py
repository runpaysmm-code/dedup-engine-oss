"""Inventory current modular source; never used as a learning input."""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path

# These are prohibited implementation identifiers from AGENTS/decisions,
# not commercial vocabulary or matching rules.
FORBIDDEN_NAMES={"SHORT_WHITELIST","COMPONENT","COLOR_KEYS","TYPE_KEYS","NETWORK",
                 "V12_STANDARD_UNITS","REFERENCE_PAIRS","STRICT_REFERENCE",
                 "approved_reference","registry"}


def audit(root):
    reports={}
    violations=[]
    for path in sorted((root/"src/dedup_engine").rglob("*.py")):
        data=path.read_bytes()
        tree=ast.parse(data,filename=str(path))
        compile(tree,str(path),"exec")
        rel=str(path.relative_to(root))
        collections=[]
        calls=[]
        comparisons=[]
        duplicates={k:v for k,v in Counter(n.name for n in tree.body if isinstance(n,ast.FunctionDef)).items() if v>1}
        for n in ast.walk(tree):
            names=[]
            if isinstance(n,ast.Name):names=[n.id]
            elif isinstance(n,ast.arg):names=[n.arg]
            elif isinstance(n,ast.Attribute):names=[n.attr]
            if set(names)&FORBIDDEN_NAMES:
                violations.append({"path":rel,"line":n.lineno,"identifier":names[0]})
            if isinstance(n,(ast.Set,ast.List,ast.Tuple,ast.Dict)):
                elements=n.keys if isinstance(n,ast.Dict) else n.elts
                literals=[x.value for x in elements if isinstance(x,ast.Constant) and isinstance(x.value,(str,int,float))]
                if literals:
                    collections.append({"line":n.lineno,"type":type(n).__name__,"literals":literals})
            if isinstance(n,ast.Call):
                func=ast.unparse(n.func)
                if func.startswith("re.") or func.rsplit(".",1)[-1] in {"open","read_text","read_bytes","write_text","write_bytes","load","loads","dump","dumps","connect","urlopen","get","post","save","exec","eval","startswith","endswith","replace"}:
                    # get() is retained only when it has a nonempty literal argument.
                    if func.endswith(".get") and not (n.args and isinstance(n.args[0],ast.Constant)):continue
                    calls.append({"line":n.lineno,"expression":ast.unparse(n)})
            if isinstance(n,ast.Compare) and any(isinstance(x,ast.Constant) for x in [n.left,*n.comparators]):
                comparisons.append({"line":n.lineno,"expression":ast.unparse(n)})
        reports[rel]={"git_blob":hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest(),
                      "lines":len(data.splitlines()),"literal_collections":collections,
                      "calls":calls,"literal_comparisons":comparisons,"duplicate_functions":duplicates}
    return {"modules":len(reports),"known_prohibited_identifiers":violations,"inventory":reports,
            "scope":"src/dedup_engine only; static inventory is not a proof of absence of arbitrary hardcoding"}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    report=audit(args.root)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("Modules",report["modules"],"known prohibited identifiers",len(report["known_prohibited_identifiers"]))
    if report["known_prohibited_identifiers"]:raise SystemExit(1)

if __name__=="__main__":main()
