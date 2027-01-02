"""Audit exact image duplicates without changing official benchmark partitions."""
import hashlib
from collections import defaultdict
import numpy as np

def audit_cache(x,y,split):
    occurrences=defaultdict(set)
    labels=defaultdict(set)
    for frame,label,part in zip(x,y,split):
        key=hashlib.sha256(frame.tobytes()).digest()
        occurrences[key].add(int(part)); labels[key].add(int(label))
    return {"rows":len(x),"unique_images":len(occurrences),
            "cross_split_duplicate_images":sum(len(v)>1 for v in occurrences.values()),
            "conflicting_label_images":sum(len(v)>1 for v in labels.values()),
            "split_counts":{str(i):int((split==i).sum()) for i in range(3)}}
