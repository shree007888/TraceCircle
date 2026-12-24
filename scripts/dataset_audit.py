import csv, hashlib, os, re
from collections import defaultdict, Counter
ROOT = "datasets/pcb_components/extracted/fine"
SPLITS = ["train","val","test"]

def board_id(name):
    m = re.match(r".*?__(.+?)_jpg", name)
    return m.group(1) if m else name

def img_hash(p):
    h = hashlib.md5()
    with open(p,"rb") as f:
        for c in iter(lambda:f.read(65536), b""): h.update(c)
    return h.hexdigest()

rows=[]
for sp in SPLITS:
    d = os.path.join(ROOT,"images",sp)
    for fn in os.listdir(d):
        p = os.path.join(d,fn)
        if not os.path.isfile(p): continue
        lp = os.path.join(ROOT,"labels",sp, os.path.splitext(fn)[0]+".txt")
        empty = (not os.path.exists(lp)) or os.path.getsize(lp)==0
        rows.append({"split":sp,"file":fn,"board":board_id(fn),"hash":img_hash(p),"empty":empty})

# duplicate groups by hash
byhash = defaultdict(list)
for r in rows: byhash[r["hash"]].append(r)
dup_groups = [g for g in byhash.values() if len(g)>1]
cross = [g for g in dup_groups if len({r["split"] for r in g})>1]

print("images:", len(rows))
print("boards:", len({r["board"] for r in rows}))
print("empty labels:", sum(r["empty"] for r in rows))
print("duplicate groups:", len(dup_groups))
print("cross-split dup groups:", len(cross))
print("boards per split:", {s: len({r['board'] for r in rows if r['split']==s}) for s in SPLITS})

os.makedirs("eval", exist_ok=True)
with open("eval/dataset_audit.csv","w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=["split","file","board","hash","empty"])
    w.writeheader(); w.writerows(rows)
