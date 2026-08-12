# ============================================================================
# FINAL FIGURES (300 dpi) — run in a FRESH Colab cell (GPU). Standalone.
# ============================================================================
import os
try:
    import google.colab; from google.colab import drive
    os.system("pip -q install ultralytics==8.3.241 grad-cam scikit-learn opencv-python matplotlib pillow")
    drive.mount('/content/drive')
except Exception: pass

# ================== EDIT IF NEEDED ==========================================
BASE_DIR = "/content/drive/MyDrive/Body Fluid smartphone/Dataset"
WORK_DIR = os.path.join(BASE_DIR, "work_full")
OUT_DIR  = os.path.join(BASE_DIR, "revised_outputs_full")
# ===========================================================================
RUN_DIR   = os.path.join(WORK_DIR, "runs")
TEST_JSON = os.path.join(WORK_DIR, "test.coco.json")
ROI_CKPT  = os.path.join(OUT_DIR, "roi_resnet18.pt")
FIG = os.path.join(OUT_DIR, "figures"); os.makedirs(FIG, exist_ok=True)
COMP = os.path.join(FIG, "_composites"); os.makedirs(COMP, exist_ok=True)
DET = os.path.join(FIG, "detections"); os.makedirs(DET, exist_ok=True)
DPI = 300
ORDER = ["YOLOv8n","YOLOv10n","YOLOv11n","YOLOv11n-seg","RT-DETR-L"]

import json, glob, shutil, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

cj = json.load(open(TEST_JSON, encoding="utf-8"))
cats = sorted(cj["categories"], key=lambda c:c["id"])
CLASS_NAMES = [c["name"] for c in cats]; NUM_CLASSES = len(CLASS_NAMES)

def fnt(sz):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]:
        if os.path.exists(p): return ImageFont.truetype(p, sz)
    return ImageFont.load_default()
def labeled(pil, letter, title, W):
    w,h=pil.size; nh=int(h*W/w); im=pil.resize((W,nh))
    hdr=70; c=Image.new("RGB",(W,nh+hdr),"white"); c.paste(im,(0,hdr))
    dr=ImageDraw.Draw(c)
    if letter: dr.text((10,12),letter,fill="black",font=fnt(48))
    dr.text((78,20),title,fill=(31,78,121),font=fnt(34)); return c
def grid(imgs,cols,gap=24):
    rows=(len(imgs)+cols-1)//cols; cw=max(i.width for i in imgs); ch=max(i.height for i in imgs)
    c=Image.new("RGB",(cols*cw+gap*(cols-1),rows*ch+gap*(rows-1)),"white")
    for k,im in enumerate(imgs):
        r,cc=divmod(k,cols); c.paste(im,(cc*(cw+gap),r*(ch+gap)))
    return c
def vstack(imgs,gap=24):
    W=max(i.width for i in imgs); H=sum(i.height for i in imgs)+gap*(len(imgs)-1)
    c=Image.new("RGB",(W,H),"white"); y=0
    for im in imgs: c.paste(im,(0,y)); y+=im.height+gap
    return c
def save(pil,name): pil.save(os.path.join(COMP,name), dpi=(DPI,DPI))

# ---- 1) collect Ultralytics per-model figures ----
for run in [d for d in glob.glob(os.path.join(RUN_DIR,"*")) if os.path.isdir(d)]:
    name=os.path.basename(run)
    for s in ["results.png","confusion_matrix_normalized.png","BoxPR_curve.png"]:
        p=os.path.join(run,s)
        if os.path.exists(p): shutil.copy2(p, os.path.join(FIG,f"{name}__{s}"))

# ---- 2) DETECTION panels from each model's best.pt ----
from ultralytics import YOLO
weights={n:os.path.join(RUN_DIR,n,"weights","best.pt") for n in ORDER}
# choose the 3 densest test fields (most annotations)
from collections import Counter
cnt=Counter(a["image_id"] for a in cj["annotations"])
id2img={im["id"]:im for im in cj["images"]}
dense=[id2img[i] for i,_ in cnt.most_common(3)]
det_models={n:YOLO(weights[n]) for n in ORDER if os.path.exists(weights[n])}
panels_for_fig4=None
for rank,im in enumerate(dense):
    path=os.path.join(BASE_DIR, im["file_name"])
    row=[]
    for L,n in zip("ABCDE",ORDER):
        if n not in det_models: continue
        r=det_models[n].predict(path, conf=0.25, imgsz=640, verbose=False)[0]
        bgr=r.plot()                       # annotated (BGR)
        rgb=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil=Image.fromarray(rgb)
        # individual file (300 dpi)
        pil.save(os.path.join(DET, f"field{rank+1}_{n}.png"), dpi=(DPI,DPI))
        row.append(labeled(pil, L, n, 1200))
    if rank==0: panels_for_fig4=row   # use densest field for the composite
print("Saved per-model annotated detections in:", DET)

# ---- 3) Grad-CAM++ + ROC (300 dpi) ----
gradcam_panel=None
if os.path.exists(ROI_CKPT):
    import torch, torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from torchvision import models, transforms as T
    from sklearn.metrics import roc_curve, auc
    from sklearn.preprocessing import label_binarize
    from pytorch_grad_cam import GradCAMPlusPlus
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    DEV="cuda" if torch.cuda.is_available() else "cpu"
    MEAN=[0.485,0.456,0.406]; STD=[0.229,0.224,0.225]; tf=T.Compose([T.ToTensor(),T.Normalize(MEAN,STD)])
    class ROIDS(Dataset):
        def __init__(s,cj,m=0.10,z=224):
            s.r=[]; s.m=m; s.z=z; idm={im["id"]:im for im in cj["images"]}
            for a in cj["annotations"]: s.r.append((idm[a["image_id"]]["file_name"],a["bbox"],a["category_id"]-1))
        def __len__(s): return len(s.r)
        def __getitem__(s,i):
            rel,(x,y,w,h),lab=s.r[i]; img=Image.open(os.path.join(BASE_DIR,rel)).convert("RGB"); W,H=img.size
            mx,my=w*s.m,h*s.m
            return tf(img.crop((max(0,int(x-mx)),max(0,int(y-my)),min(W,int(x+w+mx)),min(H,int(y+h+my)))).resize((s.z,s.z))), lab
    ds=ROIDS(cj)
    clf=models.resnet18(); clf.fc=nn.Linear(clf.fc.in_features,NUM_CLASSES)
    clf.load_state_dict(torch.load(ROI_CKPT,map_location=DEV)); clf=clf.to(DEV).eval()
    # ROC
    P=[]; Y=[]
    with torch.no_grad():
        for x,y in DataLoader(ds,batch_size=64): P.append(torch.softmax(clf(x.to(DEV)),1).cpu().numpy()); Y.append(y.numpy())
    P=np.concatenate(P); Y=np.concatenate(Y); Yb=label_binarize(Y,classes=list(range(NUM_CLASSES)))
    plt.figure(figsize=(6,5))
    for i,nm in enumerate(CLASS_NAMES):
        if Yb[:,i].sum()==0: continue
        fpr,tpr,_=roc_curve(Yb[:,i],P[:,i]); plt.plot(fpr,tpr,label=f"{nm} (AUC={auc(fpr,tpr):.2f})")
    fpr,tpr,_=roc_curve(Yb.ravel(),P.ravel()); micro=auc(fpr,tpr)
    plt.plot(fpr,tpr,'k--',lw=2,label=f"micro (AUC={micro:.2f})"); plt.plot([0,1],[0,1],':',color='gray')
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.legend(fontsize=7); plt.tight_layout()
    plt.savefig(os.path.join(FIG,"ROC_roi_classifier.png"),dpi=DPI); plt.close()
    # Grad-CAM grid
    for p in clf.parameters(): p.requires_grad=True
    eng=GradCAMPlusPlus(model=clf,target_layers=[clf.layer4[-1]])
    def dn(x):
        m=torch.tensor(MEAN).view(3,1,1); s=torch.tensor(STD).view(3,1,1); return (x.cpu()*s+m).clamp(0,1).permute(1,2,0).numpy()
    picked={}
    for i in range(len(ds)):
        _,y=ds[i]; picked.setdefault(int(y),i)
        if len(picked)==NUM_CLASSES: break
    cols=min(4,len(picked)); rows=(len(picked)+cols-1)//cols
    plt.figure(figsize=(3*cols,3*rows))
    for k,(c,idx) in enumerate(sorted(picked.items())):
        x,_=ds[idx]; xb=x.unsqueeze(0).to(DEV)
        with torch.no_grad(): pr=int(clf(xb).argmax(1))
        cam=eng(input_tensor=xb,targets=[ClassifierOutputTarget(pr)])[0]
        base=cv2.resize(dn(x),(cam.shape[1],cam.shape[0]))
        hm=cv2.applyColorMap((cam*255).astype(np.uint8),cv2.COLORMAP_JET)[:,:,::-1]/255.0
        ax=plt.subplot(rows,cols,k+1); ax.imshow(0.55*base+0.45*hm); ax.axis("off"); ax.set_title(CLASS_NAMES[c],fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(FIG,"GradCAMpp_grid.png"),dpi=DPI); plt.close()
    gradcam_panel=labeled(Image.open(os.path.join(FIG,"GradCAMpp_grid.png")).convert("RGB"),"F","Grad-CAM++",1200)
    print("Saved ROC + Grad-CAM++ at", DPI, "dpi | micro-AUC", round(micro,3))

# ---- 4) build composites (300 dpi) ----
def collect(sfx,W):
    out=[]
    for L,n in zip("ABCDE",ORDER):
        p=os.path.join(FIG,f"{n}__{sfx}")
        if os.path.exists(p): out.append(labeled(Image.open(p).convert("RGB"),L,n,W))
    return out
save(vstack(collect("results.png",2200)), "Figure2_training_curves.png")
save(grid(collect("confusion_matrix_normalized.png",1400),2), "Figure3_confusion_matrices.png")
# Figure 4 = detections A-E (+ F Grad-CAM)
if panels_for_fig4:
    f4=list(panels_for_fig4)
    if gradcam_panel is not None: f4.append(gradcam_panel)
    save(grid(f4,3), "Figure4_detections_gradcampp.png")
if os.path.exists(os.path.join(FIG,"ROC_roi_classifier.png")):
    save(labeled(Image.open(os.path.join(FIG,"ROC_roi_classifier.png")).convert("RGB"),"","ROI ROC (one-vs-rest)",1600),"Figure5_ROC.png")
save(grid(collect("BoxPR_curve.png",1400),2), "FigureS1_PR_curves.png")
print("\nDONE. Submission-ready 300-dpi figures in:", COMP)
print("Individual annotated detections in:", DET)
