import csv, os, shutil, zipfile, hashlib
from collections import defaultdict, Counter
import yaml

ROOT="."
SPLITCSV="data_splits.csv"
OUTZIP="tracecircle_yolo.zip"
TMP="tracecircle_yolo_export"
if os.path.exists(TMP): shutil.rmtree(TMP)
for sp in ["train","val","test"]:
    os.makedirs(os.path.join(TMP,"images",sp),exist_ok=True)
    os.makedirs(os.path.join(TMP,"labels",sp),exist_ok=True)

rows=list(csv.DictReader(open(SPLITCSV)))
# group duplicates by hash; keep together by majority split
groups=defaultdict(list)
for r in rows:
    groups[r["hash"]].append(r)
split_of_hash={}
for h,g in groups.items():
    c=Counter(r["split"] for r in g)
    split_of_hash[h]=c.most_common(1)[0][0]

# class names from datasets/pcb_components/data.yaml
with open("datasets/pcb_components/data.yaml") as f:
    cfg=yaml.safe_load(f)
names=cfg["names"]
# normalize list
if isinstance(names,dict): names=[names[i] for i in sorted(names,key=int)]

img_counts=Counter(); box_counts=Counter(); class_counts=Counter()
for r in rows:
    h=r["hash"]
    sp=split_of_hash[h]
    src_img=r["image_rel"]
    dst_img=os.path.join(TMP,"images",sp,os.path.basename(src_img))
    shutil.copy2(src_img,dst_img)
    img_counts[sp]+=1
    # label
    src_lbl=r["label_rel"]
    dst_lbl=os.path.join(TMP,"labels",sp,os.path.basename(src_lbl))
    if os.path.exists(src_lbl) and os.path.getsize(src_lbl)>0:
        shutil.copy2(src_lbl,dst_lbl)
        with open(src_lbl) as f:
            for line in f:
                line=line.strip()
                if not line: continue
                cls=line.split()[0]
                class_counts[cls]+=1
                box_counts[sp]+=1
    else:
        open(dst_lbl,"w").close()

# data.yaml
with open(os.path.join(TMP,"data.yaml"),"w") as f:
    f.write("path: .\n")
    f.write("train: images/train\nval: images/val\ntest: images/test\n")
    f.write(f"nc: {len(names)}\n")
    f.write("names:\n")
    for i,n in enumerate(names):
        f.write(f"  {i}: {n}\n")

# zip
with zipfile.ZipFile(OUTZIP,"w",zipfile.ZIP_DEFLATED) as z:
    for root,_,files in os.walk(TMP):
        for fn in files:
            p=os.path.join(root,fn)
            arc=os.path.relpath(p,TMP)
            z.write(p,arc)

# tile size
from PIL import Image
sample=os.path.join(TMP,"images","train",os.listdir(os.path.join(TMP,"images","train"))[0])
tile=Image.open(sample).size

print("tile size:", tile)
for sp in ["train","val","test"]:
    print(sp, "images=",img_counts[sp], "boxes=",box_counts[sp])
print("per class boxes:", dict(sorted(class_counts.items(), key=lambda x:int(x[0]))))
print("wrote", OUTZIP)
