import csv, hashlib, os, random
ROOT="datasets/pcb_components/extracted/fine"
SPLITS=["train","val","test"]
# collect boards
boards=set()
for sp in SPLITS:
    for fn in os.listdir(os.path.join(ROOT,"images",sp)):
        b=fn.split("__")[1].split("_jpg")[0] if "__" in fn else fn
        boards.add(b)
boards=sorted(boards)
random.seed(42)
random.shuffle(boards)
n=len(boards)
ntr=int(n*0.8); nva=int(n*0.1)
assign={}
for i,b in enumerate(boards):
    assign[b]="train" if i<ntr else ("val" if i<ntr+nva else "test")
# write manifest
os.makedirs("eval",exist_ok=True)
with open("eval/board_split_manifest.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow(["board","split"])
    for b in sorted(assign): w.writerow([b,assign[b]])
print({s:sum(v==s for v in assign.values()) for s in SPLITS})
