"""Audit-friendly batch predictions using a local validation-selected policy."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from src.selective import policy_predict
def run(paths,policy_path):
    from src.data_loader import MODEL,LABELS,NAMES
    from src.preprocessing import read,resize
    from src.prediction import restore,scores
    policy=json.loads(Path(policy_path).read_text())
    if policy["model_sha256"]!=hashlib.sha256(MODEL.read_bytes()).hexdigest() or policy["class_ids"]!=list(LABELS):raise ValueError("Policy does not match model or labels")
    model=restore();out=[]
    for path in paths:
        try:
            p,accepted=policy_predict([scores(model,resize(read(path)))],policy)
            best=np.argsort(-p[0],kind="stable")[:3]
            out.append({"file":str(path),"status":"candidate" if accepted[0] else "abstain","top":[{"label":NAMES[i],"probability":float(p[0,i])} for i in best]})
        except (OSError,ValueError) as e:out.append({"file":str(path),"status":"invalid","error":str(e)})
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("images",nargs="+");p.add_argument("--policy",required=True);p.add_argument("--output",type=Path,default=Path("predictions.json"))
    a=p.parse_args();result=run(a.images,a.policy);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2))
    print(f"Wrote {len(result)} rows; classification is not for safety-critical driving decisions.")
