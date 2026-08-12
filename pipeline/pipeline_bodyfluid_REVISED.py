# # Body-Fluid Smartphone Cytology — FULL REVISED PIPELINE 
# %% ============================ STEP 0 — SETUP ============================
# In Colab, uncomment the installs and the Drive mount.
# !pip -q install ultralytics==8.3.241 grad-cam pycocotools scikit-learn opencv-python pyyaml matplotlib

import os, re, json, random, shutil, glob
from collections import defaultdict, Counter
import numpy as np

try:
    from google.colab import drive          # noqa
    drive.mount('/content/drive')
    IN_COLAB = True
except Exception:
    IN_COLAB = False

# ---- EDIT THIS: folder that contains train/ valid/ test/ (+ _annotations.coco.json) ----
BASE_DIR = "/content/drive/MyDrive/Body Fluid smartphone/Dataset"

SEED = 42
IMGSZ = 640
BATCH = 16
EPOCHS = 30
PATIENCE = 10
QUICK_TEST = True   # <<< FIRST RUN: fast smoke test (1 epoch, tiny subset) to catch setup issues.
                    #     Set to False for the real full run.
SPLIT_TRAIN, SPLIT_VAL = 0.70, 0.20        # test = remainder
CONF_TH, IOU_TH = 0.25, 0.50               # matched-pair confusion thresholds
KEEP_CLASSES = ["Atypical-lymphocyte","Eosinophil","Lymphocyte","Macrophage",
                "Mesothelial cell","Monocyte","Neutrophil"]
SLIDE_MAP = {}                             # optional {photo_id: slide_id}; empty -> group by photo
_TAG = "quick" if QUICK_TEST else "full"   # isolate smoke-test artifacts from the real run
OUT_DIR = os.path.join(BASE_DIR, "revised_outputs_" + _TAG); os.makedirs(OUT_DIR, exist_ok=True)
RESPLIT_DIR = os.path.join(BASE_DIR, "work_" + _TAG); os.makedirs(RESPLIT_DIR, exist_ok=True)

def set_seed(s=SEED):
    random.seed(s); np.random.seed(s)
    try:
        import torch; torch.manual_seed(s); torch.cuda.manual_seed_all(s)
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    except Exception: pass
set_seed()

import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ULTRA_DEVICE = 0 if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE)

# %% ======================= STEP 0b — SETUP CHECK =========================
SPLITS = {"train":"train", "val":"valid", "test":"test"}   # our name -> folder name
ANN = {k: os.path.join(BASE_DIR, folder, "_annotations.coco.json") for k,folder in SPLITS.items()}
assert os.path.isdir(BASE_DIR), f"BASE_DIR not found: {BASE_DIR} (edit it in STEP 0)"
from PIL import Image
for k, folder in SPLITS.items():
    assert os.path.exists(ANN[k]), f"Missing {ANN[k]}"
    j = json.load(open(ANN[k], encoding="utf-8"))
    p = os.path.join(BASE_DIR, folder, j["images"][0]["file_name"])
    dim = Image.open(p).size if os.path.exists(p) else "img-missing"
    print(f"{k:5s}: images={len(j['images']):5d} anns={len(j['annotations']):6d} classes={len(j['categories'])} sample={dim}")
print("GPU:", torch.cuda.is_available(), "| Setup OK")

# %% ===================== STEP 1 — LOAD + MERGE COCO ======================
def load_coco(p): return json.load(open(p, encoding="utf-8"))
coco = {k: load_coco(ANN[k]) for k in SPLITS}

# unified category name -> id (by name, robust across splits)
name2id = {}
for k in SPLITS:
    for c in coco[k]["categories"]:
        name2id.setdefault(c["name"].strip(), len(name2id)+1)
new_categories = [{"id":v,"name":k,"supercategory":""} for k,v in name2id.items()]

all_imgs, all_anns = [], []
for k, folder in SPLITS.items():
    j = coco[k]; id2name = {c["id"]:c["name"].strip() for c in j["categories"]}
    for im in j["images"]:
        w = im.get("width"); h = im.get("height")
        if not w or not h:
            w,h = Image.open(os.path.join(BASE_DIR, folder, im["file_name"])).size
        all_imgs.append({"old_split":folder,"old_id":im["id"],
                         "file_name":f"{folder}/{im['file_name']}","width":int(w),"height":int(h)})
    for a in j["annotations"]:
        all_anns.append({"old_split":folder,"image_id_old":a["image_id"],
                         "category_id_new":name2id[id2name[a["category_id"]]],
                         "bbox":a["bbox"],"area":a.get("area", a["bbox"][2]*a["bbox"][3]),
                         "iscrowd":a.get("iscrowd",0),"segmentation":a.get("segmentation",[])})
print("Merged pool:", len(all_imgs), "images,", len(all_anns), "annotations,", len(new_categories), "classes")

# %% ============ STEP 2 — RESTRICT TO 7 CLASSES (match manuscript) ========
def restrict_to_classes(imgs, anns, cats, keep_names):
    keep = set(n.strip().lower() for n in keep_names)
    id2name = {int(c["id"]):c["name"] for c in cats}
    keep_ids = {cid for cid,nm in id2name.items() if nm.strip().lower() in keep}
    anns = [a for a in anns if int(a["category_id_new"]) in keep_ids]
    kept = sorted(keep_ids, key=lambda i:id2name[i].lower())
    old2new = {old:i+1 for i,old in enumerate(kept)}
    new_cats = [{"id":i+1,"name":id2name[old],"supercategory":""} for i,old in enumerate(kept)]
    for a in anns: a["category_id_new"] = old2new[int(a["category_id_new"])]
    return imgs, anns, new_cats
all_imgs, all_anns, new_categories = restrict_to_classes(all_imgs, all_anns, new_categories, KEEP_CLASSES)
CLASS_NAMES = [c["name"] for c in new_categories]; NUM_CLASSES = len(CLASS_NAMES)
print("Kept", NUM_CLASSES, "classes:", CLASS_NAMES)

# %% ============ STEP 3 — LEAK-FREE GROUP (photo/slide) SPLIT ============
def group_key(fn):
    base = fn.split("/")[-1]
    m = re.search(r'(IMG[_\-]?\d+)', base, flags=re.IGNORECASE)
    pid = m.group(1).upper().replace("-","_") if m else base.split(".rf.")[0]
    return SLIDE_MAP.get(pid, pid)

def grouped_split(imgs, anns, cats, seed=SEED, tr=SPLIT_TRAIN, va=SPLIT_VAL):
    merged_images, k2n, nid = [], {}, 1
    for im in imgs:
        key = (im["old_split"], im["old_id"], im["file_name"]); k2n[key] = nid
        merged_images.append({"id":nid,"file_name":im["file_name"],"width":im["width"],"height":im["height"]}); nid+=1
    s2f = defaultdict(dict)
    for im in imgs: s2f[im["old_split"]][im["old_id"]] = im["file_name"]
    merged_anns, aid = [], 1
    for a in anns:
        fn = s2f[a["old_split"]].get(a["image_id_old"])
        if fn is None: continue
        ni = k2n.get((a["old_split"], a["image_id_old"], fn))
        if ni is None: continue
        merged_anns.append({"id":aid,"image_id":ni,"category_id":int(a["category_id_new"]),
                            "bbox":a["bbox"],"area":float(a["area"]),"iscrowd":int(a["iscrowd"]),
                            "segmentation":a["segmentation"]}); aid+=1
    g2i = defaultdict(list)
    for im in merged_images: g2i[group_key(im["file_name"])].append(im["id"])
    groups = sorted(g2i); random.Random(seed).shuffle(groups)
    n = len(groups); ntr, nva = int(n*tr), int(n*va)
    g_tr, g_va, g_te = set(groups[:ntr]), set(groups[ntr:ntr+nva]), set(groups[ntr+nva:])
    assert not (g_tr&g_va) and not (g_tr&g_te) and not (g_va&g_te), "LEAKAGE!"
    def ids(gs):
        s=set()
        for g in gs: s.update(g2i[g])
        return s
    sets = {"train":ids(g_tr), "val":ids(g_va), "test":ids(g_te)}
    def build(idset):
        return {"images":[im for im in merged_images if im["id"] in idset],
                "annotations":[an for an in merged_anns if an["image_id"] in idset],
                "categories":cats}
    return {k:build(v) for k,v in sets.items()}, {"groups":n,"train":len(g_tr),"val":len(g_va),"test":len(g_te)}

coco_new, ginfo = grouped_split(all_imgs, all_anns, new_categories)
NEW_ANN = {}
for k in ["train","val","test"]:
    NEW_ANN[k] = os.path.join(RESPLIT_DIR, f"{k}.coco.json")
    json.dump(coco_new[k], open(NEW_ANN[k],"w",encoding="utf-8"), ensure_ascii=False)
print("LEAK-FREE split | groups:", ginfo, "| images:",
      {k:len(coco_new[k]["images"]) for k in coco_new})
if QUICK_TEST:
    EPOCHS = 1
    for k in coco_new:
        keep = set(im["id"] for im in coco_new[k]["images"][:60])
        coco_new[k]["images"] = [im for im in coco_new[k]["images"] if im["id"] in keep]
        coco_new[k]["annotations"] = [a for a in coco_new[k]["annotations"] if a["image_id"] in keep]
    print("*** QUICK_TEST ON: trimmed to", {k:len(coco_new[k]["images"]) for k in coco_new}, "images, EPOCHS=1. Set QUICK_TEST=False for the real run. ***")

# %% ================= STEP 4 — CLASS DISTRIBUTION (Table S1) ==============
def counts(cj):
    id2n = {c["id"]:c["name"] for c in cj["categories"]}; c = defaultdict(int)
    for a in cj["annotations"]: c[id2n[a["category_id"]]] += 1
    return c
dist = {k:counts(coco_new[k]) for k in coco_new}
rows = [["class","train","val","test","TOTAL"]]
for nm in sorted(CLASS_NAMES, key=lambda n:-(dist["train"][n]+dist["val"][n]+dist["test"][n])):
    t,v,e = dist["train"][nm], dist["val"][nm], dist["test"][nm]
    rows.append([nm,t,v,e,t+v+e]); print(f"{nm:24s}{t:7d}{v:7d}{e:7d}{t+v+e:8d}")
import csv
with open(os.path.join(OUT_DIR,"TableS1_class_distribution.csv"),"w",newline="") as f:
    csv.writer(f).writerows(rows)
print("Saved TableS1_class_distribution.csv")

# %% ============= STEP 5 — COCO -> YOLO (LOCAL disk = fast) ==============
# IMPORTANT: build the YOLO dataset on Colab LOCAL disk (/content), NOT on Drive.
# Google Drive (FUSE) has no symlinks and slow I/O -> copying ~14k full-res images
# there takes ~1h AND makes every training epoch read from Drive (very slow).
# Local disk: copy each image ONCE (detection), local-symlink for segmentation.
LOCAL_ROOT = "/content/yolo_ds" if IN_COLAB else os.path.join(RESPLIT_DIR, "yolo_ds")
YROOT = os.path.join(LOCAL_ROOT, "det")
if os.path.exists(YROOT): shutil.rmtree(YROOT)
YSPLIT = {"train":"train","val":"val","test":"test"}
for s in YSPLIT:
    os.makedirs(os.path.join(YROOT,"images",s), exist_ok=True)
    os.makedirs(os.path.join(YROOT,"labels",s), exist_ok=True)

def _flat(fn): return fn.replace("/","__")
def seg_coverage(cj):
    n=sum(1 for a in cj["annotations"] if a.get("segmentation"))
    return n/max(1,len(cj["annotations"]))
USE_SEG = min(seg_coverage(coco_new[k]) for k in coco_new) > 0.95
print("Segmentation coverage high enough for -seg model:", USE_SEG)

def build_det(cj, split):
    by=defaultdict(list)
    for a in cj["annotations"]: by[a["image_id"]].append(a)
    n=len(cj["images"])
    for i,im in enumerate(cj["images"]):
        rel=im["file_name"]; W,H=im["width"],im["height"]; flat=_flat(rel)
        dst=os.path.join(YROOT,"images",split,flat)
        if not os.path.exists(dst): shutil.copy2(os.path.join(BASE_DIR,rel), dst)   # copy ONCE, to local disk
        lines=[]
        for a in by[im["id"]]:
            cls=a["category_id"]-1; x,y,w,h=a["bbox"]
            lines.append(f"{cls} {(x+w/2)/W:.6f} {(y+h/2)/H:.6f} {w/W:.6f} {h/H:.6f}")
        open(os.path.join(YROOT,"labels",split, os.path.splitext(flat)[0]+".txt"),"w").write("\n".join(lines))
        if (i+1)%1000==0: print(f"  {split}: copied {i+1}/{n} images")
for s in YSPLIT: build_det(coco_new[s], s)
print("Built LOCAL YOLO detection dataset at", YROOT)

if USE_SEG:
    YROOT_SEG = os.path.join(LOCAL_ROOT, "seg")
    if os.path.exists(YROOT_SEG): shutil.rmtree(YROOT_SEG)
    for s in YSPLIT:
        os.makedirs(os.path.join(YROOT_SEG,"images",s),exist_ok=True)
        os.makedirs(os.path.join(YROOT_SEG,"labels",s),exist_ok=True)
    def build_seg(cj, split):
        by=defaultdict(list)
        for a in cj["annotations"]: by[a["image_id"]].append(a)
        for im in cj["images"]:
            rel=im["file_name"]; W,H=im["width"],im["height"]; flat=_flat(rel)
            src=os.path.join(YROOT,"images",split,flat)              # reuse the local copy
            dst=os.path.join(YROOT_SEG,"images",split,flat)
            if not os.path.exists(dst):
                try: os.symlink(src,dst)                              # local symlink = instant
                except Exception: shutil.copy2(src,dst)
            lines=[]
            for a in by[im["id"]]:
                if not a.get("segmentation"): continue
                cls=a["category_id"]-1; poly=a["segmentation"][0]
                pts=" ".join(f"{poly[i]/W:.6f} {poly[i+1]/H:.6f}" for i in range(0,len(poly)-1,2))
                lines.append(f"{cls} {pts}")
            open(os.path.join(YROOT_SEG,"labels",split, os.path.splitext(flat)[0]+".txt"),"w").write("\n".join(lines))
    for s in YSPLIT: build_seg(coco_new[s], s)
    print("Built LOCAL YOLO segmentation dataset at", YROOT_SEG)

import yaml
def make_yaml(root, path):
    d={"path":root,"train":"images/train","val":"images/val","test":"images/test",
       "nc":NUM_CLASSES,"names":CLASS_NAMES}
    yaml.safe_dump(d, open(path,"w"), sort_keys=False); return path
DATA_DET = make_yaml(YROOT, os.path.join(RESPLIT_DIR,"data_det.yaml"))
DATA_SEG = make_yaml(YROOT_SEG, os.path.join(RESPLIT_DIR,"data_seg.yaml")) if USE_SEG else None


# %% ==================== STEP 6 — TRAIN 5 MODELS (resumable) =========
# CRASH-SAFE: checkpoints are written to Drive every epoch. If the runtime stops
# or the connection drops, just RE-RUN the whole cell: finished models are skipped
# and a partially-trained model resumes from its last epoch. You never restart from 0.
from ultralytics import YOLO
MODELS = {"YOLOv8n":("yolov8n.pt",DATA_DET,False),
          "YOLOv10n":("yolov10n.pt",DATA_DET,False),
          "YOLOv11n":("yolo11n.pt",DATA_DET,False),
          "RT-DETR-L":("rtdetr-l.pt",DATA_DET,False)}
if USE_SEG: MODELS["YOLOv11n-seg"] = ("yolo11n-seg.pt", DATA_SEG, True)

RUN_DIR = os.path.join(RESPLIT_DIR, "runs")   # on Drive -> survives disconnects (folder is per-mode)
os.makedirs(RUN_DIR, exist_ok=True)
best = {}
for name,(weights,data,is_seg) in MODELS.items():
    run = os.path.join(RUN_DIR, name)
    bpt = os.path.join(run, "weights", "best.pt")
    lpt = os.path.join(run, "weights", "last.pt")
    done = os.path.join(RUN_DIR, name + ".DONE")
    best[name] = bpt
    if os.path.exists(done) and os.path.exists(bpt):
        print(f"[SKIP] {name} already finished -> {bpt}"); continue
    set_seed(SEED)
    try:
        if os.path.exists(lpt):
            print(f"[RESUME] {name} from last checkpoint")
            YOLO(lpt).train(resume=True)
        else:
            print(f"\n===== TRAIN {name} (from scratch) =====")
            YOLO(weights).train(data=data, epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH,
                                patience=PATIENCE, device=ULTRA_DEVICE, project=RUN_DIR,
                                name=name, exist_ok=True, seed=SEED)
        open(done, "w").write("ok")     # mark complete only after train() returns
        print(f"[DONE] {name} -> {bpt}")
    except Exception as ex:
        print(f"[ERROR] {name}: {ex}\n  -> re-run the cell to resume this model.")
        raise

# %% ============ STEP 7 — EVALUATE (full test, matched-pair) =============
def iou_xyxy(a, b):
    ix1=np.maximum(a[:,None,0],b[None,:,0]); iy1=np.maximum(a[:,None,1],b[None,:,1])
    ix2=np.minimum(a[:,None,2],b[None,:,2]); iy2=np.minimum(a[:,None,3],b[None,:,3])
    iw=np.clip(ix2-ix1,0,None); ih=np.clip(iy2-iy1,0,None); inter=iw*ih
    aa=(a[:,2]-a[:,0])*(a[:,3]-a[:,1]); ab=(b[:,2]-b[:,0])*(b[:,3]-b[:,1])
    return inter/(aa[:,None]+ab[None,:]-inter+1e-9)

def gt_boxes(cj):
    id2img={im["id"]:im for im in cj["images"]}; d=defaultdict(list)
    for a in cj["annotations"]:
        x,y,w,h=a["bbox"]; d[a["image_id"]].append((a["category_id"]-1,[x,y,x+w,y+h]))
    return id2img, d

def collect_pairs(model_path, cj, folder, conf=CONF_TH, iou_th=IOU_TH):
    model=YOLO(model_path); id2img,gtd=gt_boxes(cj); BG=NUM_CLASSES
    y_true,y_pred=[],[]
    for im in cj["images"]:
        path=os.path.join(BASE_DIR, im["file_name"])
        r=model.predict(path, imgsz=IMGSZ, conf=conf, verbose=False, device=ULTRA_DEVICE)[0]
        pb=r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0,4))
        pc=r.boxes.cls.cpu().numpy().astype(int) if r.boxes is not None else np.zeros((0,),int)
        gts=gtd[im["id"]]; gb=np.array([g[1] for g in gts],float) if gts else np.zeros((0,4))
        gc=np.array([g[0] for g in gts],int) if gts else np.zeros((0,),int)
        matched_g=set(); matched_p=set()
        if len(pb) and len(gb):
            iou=iou_xyxy(pb,gb)
            order=np.dstack(np.unravel_index(np.argsort(-iou,axis=None),iou.shape))[0]
            for pi,gi in order:
                if iou[pi,gi]<iou_th: break
                if pi in matched_p or gi in matched_g: continue
                matched_p.add(pi); matched_g.add(gi)
                y_true.append(int(gc[gi])); y_pred.append(int(pc[pi]))
        for gi in range(len(gb)):
            if gi not in matched_g: y_true.append(int(gc[gi])); y_pred.append(BG)   # FN
        for pi in range(len(pb)):
            if pi not in matched_p: y_true.append(BG); y_pred.append(int(pc[pi]))   # FP
    return np.array(y_true), np.array(y_pred)

from sklearn.metrics import classification_report, confusion_matrix
os.makedirs(os.path.join(OUT_DIR,"eval"), exist_ok=True)
PAIRS = {}
for name in MODELS:
    yt,yp = collect_pairs(best[name], coco_new["test"], SPLITS["test"])
    PAIRS[name]=(yt,yp)
    labels=list(range(NUM_CLASSES))
    rep=classification_report(yt,yp,labels=labels,target_names=CLASS_NAMES,zero_division=0,digits=3)
    print(f"\n===== {name} (TEST, full) =====\n{rep}")
    open(os.path.join(OUT_DIR,"eval",f"{name}_report.txt"),"w").write(rep)
    cm=confusion_matrix(yt,yp,labels=list(range(NUM_CLASSES+1)))
    np.savetxt(os.path.join(OUT_DIR,"eval",f"{name}_confusion.csv"),cm,fmt="%d",delimiter=",")

# %% ================= STEP 8 — BOOTSTRAP 95% CI ==========================
from sklearn.metrics import f1_score, precision_score, recall_score
def bootstrap_ci(yt,yp,labels,n_boot=1000,seed=SEED):
    yt=np.asarray(yt); yp=np.asarray(yp); rng=np.random.default_rng(seed)
    def mets(a,b):
        return {"macro_f1":f1_score(a,b,labels=labels,average="macro",zero_division=0),
                "weighted_f1":f1_score(a,b,labels=labels,average="weighted",zero_division=0),
                "macro_precision":precision_score(a,b,labels=labels,average="macro",zero_division=0),
                "macro_recall":recall_score(a,b,labels=labels,average="macro",zero_division=0)}
    keys=list(mets(yt,yp)); acc={k:[] for k in keys}; n=len(yt)
    for _ in range(n_boot):
        idx=rng.integers(0,n,n); m=mets(yt[idx],yp[idx])
        for k in keys: acc[k].append(m[k])
    pt=mets(yt,yp); return {k:(round(pt[k],3),round(np.percentile(acc[k],2.5),3),round(np.percentile(acc[k],97.5),3)) for k in keys}

ci_rows=[["model","metric","point","ci_low","ci_high"]]
for name,(yt,yp) in PAIRS.items():
    ci=bootstrap_ci(yt,yp,list(range(NUM_CLASSES)))
    print(f"\n{name}:")
    for k,(p,lo,hi) in ci.items():
        print(f"  {k}: {p} (95% CI {lo}-{hi})"); ci_rows.append([name,k,p,lo,hi])
with open(os.path.join(OUT_DIR,"bootstrap_CI.csv"),"w",newline="") as f: csv.writer(f).writerows(ci_rows)
print("Saved bootstrap_CI.csv")

# %% ============ STEP 8b — DETECTION METRICS via val() -> Table 1 & 2 =====
det_rows=[["model","precision","recall","mAP50","mAP50_95"]]
perclass_rows=[["model","class","precision","recall","mAP50","mAP50_95"]]
for name,(weights,data,is_seg) in MODELS.items():
    try:
        b=YOLO(best[name]).val(data=data, split="test", imgsz=IMGSZ, device=ULTRA_DEVICE, verbose=False).box
        det_rows.append([name, round(float(b.mp),3), round(float(b.mr),3), round(float(b.map50),3), round(float(b.map),3)])
        for i,ci in enumerate(b.ap_class_index):
            p,r,ap50,ap = b.class_result(i)
            perclass_rows.append([name, CLASS_NAMES[int(ci)], round(float(p),3), round(float(r),3), round(float(ap50),3), round(float(ap),3)])
    except Exception as e:
        print("val() failed for", name, "->", e)
csv.writer(open(os.path.join(OUT_DIR,"Table1_overall_detection.csv"),"w",newline="")).writerows(det_rows)
csv.writer(open(os.path.join(OUT_DIR,"Table2_perclass_detection.csv"),"w",newline="")).writerows(perclass_rows)
print("Saved Table1_overall_detection.csv, Table2_perclass_detection.csv")

# %% ======= STEP 8c — CLASSIFICATION BY SPLIT (confusion-based) -> Table 3 ==
EVAL_MAX = 1200   # cap train/val images for the confusion report (test uses ALL)
def subset_coco(cj, nmax):
    if nmax is None or len(cj["images"])<=nmax: return cj
    keep=set(im["id"] for im in cj["images"][:nmax])
    return {"images":[im for im in cj["images"] if im["id"] in keep],
            "annotations":[a for a in cj["annotations"] if a["image_id"] in keep],
            "categories":cj["categories"]}
cls_rows=[["model","split","macro_f1","weighted_f1","macro_precision","macro_recall","n_pairs"]]
L=list(range(NUM_CLASSES))
for name in MODELS:
    for sp in ["train","val","test"]:
        cj = coco_new[sp] if sp=="test" else subset_coco(coco_new[sp], EVAL_MAX)
        yt,yp = collect_pairs(best[name], cj, sp)
        cls_rows.append([name, sp,
            round(f1_score(yt,yp,labels=L,average="macro",zero_division=0),3),
            round(f1_score(yt,yp,labels=L,average="weighted",zero_division=0),3),
            round(precision_score(yt,yp,labels=L,average="macro",zero_division=0),3),
            round(recall_score(yt,yp,labels=L,average="macro",zero_division=0),3), len(yt)])
csv.writer(open(os.path.join(OUT_DIR,"Table3_classification_by_split.csv"),"w",newline="")).writerows(cls_rows)
print("Saved Table3_classification_by_split.csv")

# %% ============ STEP 9 — ROI ResNet18 CLASSIFIER + Grad-CAM++ ===========
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms as T
IMAGENET_MEAN=[0.485,0.456,0.406]; IMAGENET_STD=[0.229,0.224,0.225]
_tf = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

class ROIDataset(Dataset):
    """Crops each annotated cell (bbox + 10% margin) and resizes to 224x224."""
    def __init__(self, cj, margin=0.10, size=224):
        self.recs=[]; self.size=size; self.margin=margin
        id2img={im["id"]:im for im in cj["images"]}
        for a in cj["annotations"]:
            im=id2img[a["image_id"]]; self.recs.append((im["file_name"], a["bbox"], a["category_id"]-1))
    def __len__(self): return len(self.recs)
    def __getitem__(self, i):
        rel,(x,y,w,h),lab=self.recs[i]
        img=Image.open(os.path.join(BASE_DIR,rel)).convert("RGB"); W,Hh=img.size
        mx,my=w*self.margin, h*self.margin
        l=max(0,int(x-mx)); t=max(0,int(y-my)); r=min(W,int(x+w+mx)); b=min(Hh,int(y+h+my))
        crop=img.crop((l,t,r,b)).resize((self.size,self.size))
        return _tf(crop), lab

roi_train=ROIDataset(coco_new["train"]); roi_test=ROIDataset(coco_new["test"])
dl_tr=DataLoader(roi_train,batch_size=64,shuffle=True,num_workers=2)
dl_te=DataLoader(roi_test,batch_size=64,shuffle=False,num_workers=2)

ROI_CKPT=os.path.join(OUT_DIR,"roi_resnet18.pt")
clf=models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
clf.fc=nn.Linear(clf.fc.in_features, NUM_CLASSES); clf=clf.to(DEVICE)
if os.path.exists(ROI_CKPT):                 # crash-safe: skip ROI training if already done
    clf.load_state_dict(torch.load(ROI_CKPT, map_location=DEVICE))
    print("[SKIP] ROI classifier already trained ->", ROI_CKPT)
else:
    opt=torch.optim.AdamW(clf.parameters(),lr=1e-3,weight_decay=1e-4); crit=nn.CrossEntropyLoss()
    def run_epoch(dl,train=True):
        clf.train(train); tot=cor=0
        for x,y in dl:
            x,y=x.to(DEVICE),y.to(DEVICE)
            with torch.set_grad_enabled(train):
                out=clf(x); loss=crit(out,y)
                if train: opt.zero_grad(); loss.backward(); opt.step()
            cor+=(out.argmax(1)==y).sum().item(); tot+=y.numel()
        return cor/max(1,tot)
    for ep in range(1 if QUICK_TEST else 5):
        tra=run_epoch(dl_tr,True); tea=run_epoch(dl_te,False)
        print(f"ROI epoch {ep+1}: train_acc={tra:.3f} test_acc={tea:.3f}")
    torch.save(clf.state_dict(), ROI_CKPT)

# ---- Quantitative Grad-CAM++ : fraction of activation inside the cell ----
import cv2
from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
def denorm(x):
    m=torch.tensor(IMAGENET_MEAN).view(3,1,1); s=torch.tensor(IMAGENET_STD).view(3,1,1)
    return (x.cpu()*s+m).clamp(0,1).permute(1,2,0).numpy()
def otsu_mask(img01):
    hsv=cv2.cvtColor((img01*255).astype(np.uint8),cv2.COLOR_RGB2HSV)
    _,m=cv2.threshold(hsv[:,:,1],0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    return cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)).astype(bool)
def frac(cam,mask):
    cam=np.clip(cam,0,None); t=cam.sum(); return float(cam[mask].sum()/t) if t>0 else np.nan
for p in clf.parameters(): p.requires_grad=True
clf.eval(); cam_engine=GradCAMPlusPlus(model=clf, target_layers=[clf.layer4[-1]])
inside=defaultdict(list)
for i in range(len(roi_test)):
    x,y=roi_test[i]; xb=x.unsqueeze(0).to(DEVICE)
    with torch.no_grad(): pred=int(clf(xb).argmax(1))
    cam=cam_engine(input_tensor=xb, targets=[ClassifierOutputTarget(pred)])[0]
    img01=cv2.resize(denorm(x),(cam.shape[1],cam.shape[0]))
    inside[CLASS_NAMES[int(y)]].append(frac(cam, otsu_mask(img01)))
gc_rows=[["class","N","inside_cell_mean","inside_cell_sd"]]; allv=[]
for nm in CLASS_NAMES:
    v=[a for a in inside.get(nm,[]) if not np.isnan(a)]
    if not v: continue
    allv+=v; gc_rows.append([nm,len(v),round(np.mean(v),3),round(np.std(v),3)])
    print(f"{nm:24s} n={len(v):5d}  inside_cell={np.mean(v):.2f}±{np.std(v):.2f}")
print(f"OVERALL inside_cell={np.mean(allv):.2f}±{np.std(allv):.2f} (N={len(allv)})")
with open(os.path.join(OUT_DIR,"gradcampp_quantification.csv"),"w",newline="") as f: csv.writer(f).writerows(gc_rows)

# %% ============ STEP 10 — EXPORT BEST MODEL (deployment) ================
# Pick the balanced model for deployment (YOLOv11n-seg if trained, else YOLOv11n)
DEPLOY = "YOLOv11n-seg" if USE_SEG else "YOLOv11n"
shutil.copy2(best[DEPLOY], os.path.join(OUT_DIR, "deploy_best.pt"))
print("\nAll done. Outputs in:", OUT_DIR)
print("  - TableS1_class_distribution.csv")
print("  - eval/<model>_report.txt, <model>_confusion.csv")
print("  - bootstrap_CI.csv")
print("  - gradcampp_quantification.csv")
print("  - roi_resnet18.pt, deploy_best.pt")
