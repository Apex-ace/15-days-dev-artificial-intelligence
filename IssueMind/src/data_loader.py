"""Read and verify source tables and repository-level partitions."""
from pathlib import Path
import numpy as np
import pandas as pd
from .config import DATA, Config
from .preprocessing import texts

def load(folder=DATA):
    folder=Path(folder)
    issues=pd.read_csv(folder/"issues.csv",keep_default_na=False)
    pairs=pd.read_csv(folder/"duplicate_pairs.csv")
    required={"issue_id","repository","title","description","category","status","created_at","duplicate_group"}
    if issues.empty or required-set(issues) or not issues.issue_id.is_unique:
        raise ValueError("Invalid issue schema or duplicate IDs.")
    if not pd.api.types.is_integer_dtype(issues.issue_id) or (issues.issue_id<=0).any():
        raise ValueError("Issue IDs must be positive integers.")
    if not issues.repository.map(lambda x:isinstance(x,str) and bool(x.strip())).all() or not all(texts(issues)):
        raise ValueError("Every issue requires a repository and nonempty text.")
    if pairs.empty or set(pairs)!={"issue_a","issue_b","is_duplicate"} or pairs.duplicated(["issue_a","issue_b"]).any():
        raise ValueError("Invalid pair schema or repeated pair.")
    if not pairs.is_duplicate.isin([0,1]).all() or set(pairs.issue_a)&set(pairs.issue_b) or (set(pairs.issue_a)|set(pairs.issue_b))-set(issues.issue_id):
        raise ValueError("Invalid IDs, query/candidate overlap or labels.")
    issues=issues.set_index("issue_id")
    a,b=issues.loc[pairs.issue_a],issues.loc[pairs.issue_b]
    if not np.all(a.repository.to_numpy()==b.repository.to_numpy()):
        raise ValueError("The provided benchmark must use same-repository pairs.")
    truth=(a.duplicate_group.to_numpy()!="")&(a.duplicate_group.to_numpy()==b.duplicate_group.to_numpy())
    if not np.array_equal(truth,pairs.is_duplicate.to_numpy().astype(bool)):
        raise ValueError("Pair labels conflict with duplicate groups.")
    if (issues.loc[issues.duplicate_group!=""].groupby("duplicate_group").repository.nunique()>1).any():
        raise ValueError("Duplicate groups span repositories.")
    return issues,pairs

def split(issues,pairs,config=Config()):
    repos=np.array(sorted(issues.repository.unique()))
    if config.train_repositories+config.validation_repositories>=len(repos):
        raise ValueError("Must reserve at least one test repository.")
    repos=np.random.default_rng(config.seed).permutation(repos)
    a=config.train_repositories
    b=a+config.validation_repositories
    partitions={}
    for name,names in zip(("train","validation","test"),(repos[:a],repos[a:b],repos[b:])):
        frame=issues[issues.repository.isin(names)].copy()
        subset=pairs[pairs.issue_a.isin(frame.index)].copy()
        if subset.is_duplicate.nunique()!=2 or not subset.issue_b.isin(frame.index).all():
            raise ValueError(f"Invalid {name} benchmark partition.")
        partitions[name]=(frame,subset)
    return partitions

def full_pairs(issues,pairs):
    """Expand the labeled query set against every other issue in its repository (same candidate scope as search)."""
    queries=issues.loc[pairs.issue_a.unique()]
    pool=issues
    rows=[]
    for qid,q in queries.iterrows():
        for cid,c in pool[(pool.repository==q.repository)&(pool.index!=qid)].iterrows():
            rows.append((qid,cid,int(bool(q.duplicate_group) and q.duplicate_group==c.duplicate_group)))
    return pd.DataFrame(rows,columns=["issue_a","issue_b","is_duplicate"])
