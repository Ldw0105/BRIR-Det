"""COCO bbox and confidence-0.50 evaluation and serial same-device latency measurements."""
import argparse
import csv
import gc
import json
import time
FAST_INPUT = False
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

from common import OUT, PACKAGE, SPLIT, model_stem
import cv2
import numpy as np
import torch
import torchvision
import ultralytics
from ultralytics.utils.ops import xywh2xyxy
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from release_rod_detection.dual_scale_candidates import CandidatePool, image_tensor, square, observe
from release_rod_detection.predictor import ReleaseRodDetector, read_image

PRED=OUT/"evaluation"
PRED.mkdir(exist_ok=True)
MODES = [("YOLOv8s", 1), ("YOLO11s", 1), ("BRIR-Det w/o BCR", 2),
         ("BRIR-Det w/o DSIR", 2), ("BRIR-Det", 2)]
TIMED_MODELS = ["YOLOv8s", "YOLO11s", "BRIR-Det"]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def save(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf8")
    tmp.replace(path)

def tag(name,views):
    stems = {"BRIR-Det": "complete_method", "BRIR-Det w/o DSIR": "boundary_refinement",
             "BRIR-Det w/o BCR": "instance_selection"}
    return stems.get(name, model_stem(name)) + "_" + str(views)

def data(split):
    truth=read(PACKAGE / "results/ground_truth" / (split + ".json"))
    lookup={r["image_id"]:r for r in csv.DictReader((SPLIT/"manifest.csv").open(encoding="utf-8-sig")) if r["split"]==split}
    assert len(truth["images"])==len(lookup)=={"val":71,"test":72}[split]
    return truth,[(im["id"],SPLIT / lookup[Path(im["file_name"]).stem]["image"]) for im in truth["images"]]

def metrics(truth,dets):
    from matching import pair
    gt=COCO(); gt.dataset=deepcopy(truth)
    gt.dataset.setdefault("categories",[{"id":1,"name":"release_rod_handle"}])
    gt.dataset.setdefault("info",{})
    gt.createIndex()
    if dets:
        dt=gt.loadRes(deepcopy(dets))
    else:
        dt=COCO();dt.dataset={**deepcopy(truth),"annotations":[]};dt.createIndex()
    ev=COCOeval(gt,dt,"bbox");ev.evaluate();ev.accumulate();ev.summarize()
    p=ev.eval["precision"][:,:,0,0,-1]
    matched=pair(truth["annotations"],dets)
    tp=len(matched); fp=sum(d["score"]>=.5 for d in dets)-tp; fn=len(truth["annotations"])-tp
    return dict(ap=float(ev.stats[0]),ap50=float(ev.stats[1]),ap75=float(ev.stats[2]),
                ap95=float(p[-1][p[-1]>=0].mean()),tp=tp,fn=fn,fp=fp,
                precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn))

def detector(name,views):
    weight=PACKAGE/"weights"
    if name == "YOLOv8s":
        stem=model_stem(name)
        from release_rod_detection.checkpoints import load_detector
        model, _ = load_detector(weight / f"{stem}_epoch100.pt", "cuda")
        def predict(image, image_id):
            full, geometry = square(image, fast_input=FAST_INPUT)
            tensor = image_tensor(full, torch.device("cuda"), fast_input=FAST_INPUT)
            output = model(tensor)[0][0]
            assert output.ndim == 2 and output.shape[0] == 5
            scores, indices = output[4].topk(300)
            boxes = xywh2xyxy(output[:4, indices].T).contiguous()
            return CandidatePool(boxes, scores, geometry).detections(image_id)
        return predict,sum(p.numel() for p in model.parameters())
    parent="boundary_contrast" if name in ("BRIR-Det w/o DSIR","BRIR-Det") else "native"
    selector=weight/(parent+"_missed_instance_selector_seed17.pt") if name in ("BRIR-Det","BRIR-Det w/o BCR") else None
    d=ReleaseRodDetector(weight/(parent+"_detector_epoch100.pt"),selector,device="cuda",fast_input=FAST_INPUT)
    params=sum(p.numel() for p in d.candidates.model.parameters())+ (sum(p.numel() for p in d.selector.parameters()) if d.selector else 0)
    if views==2:return d.predict,params
    def single(im,iid):
        full,geom=square(im,fast_input=FAST_INPUT);v=observe(d.candidates,full,geom)
        return CandidatePool(v.grid,v.probability,geom).detections(iid)
    return single,params

def check_geometry():
    gt,rows=data("val"); arr=read_image(rows[0][1]);_,(w,h,side,ox,oy)=square(arr)
    original=np.array([[1,3,w-4,h-2]],dtype=float)
    padding=np.array([ox,oy,ox,oy]);full=(original+padding)*1280/side
    half=full*.5+320
    for x in [full,(half-320)*2]:
        np.testing.assert_allclose(x*side/1280-padding,original,atol=1e-6)

@torch.inference_mode()
def evaluate(names):
    check_geometry()
    for name,views in MODES:
        if name not in names:continue
        key=tag(name,views)
        pred,params=detector(name,views)
        for split in ("val","test"):
            gt,rows=data(split)
            dets=[d for iid,path in rows for d in pred(read_image(path),iid)]
            for d in dets:assert np.isfinite(d["bbox"]).all() and 0<=d["score"]<=1
            save(PRED/(key+"_"+split+"_boxes.json"),dets)
            result=metrics(gt,dets)
            save(PRED/(key+"_"+split+"_metrics.json"),dict(method=name,views=views,parameters=params,**result))
        del pred;gc.collect();torch.cuda.empty_cache()

@torch.inference_mode()
def timed_round(name, views, rep, images, order):
    pred, count = detector(name, views)
    for iid, img in images[:10]:
        pred(img, iid)
    records = []
    for i in order:
        iid, img = images[i]
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        pred(img, iid)
        torch.cuda.synchronize()
        records.append(dict(repeat=rep, image_id=iid, ms=(time.perf_counter_ns()-start)/1e6))
    del pred
    gc.collect()
    torch.cuda.empty_cache()
    return count, records


@torch.inference_mode()
def benchmark(names):
    import platform
    dest=OUT/"timing";dest.mkdir(exist_ok=True)
    _,rows=data("val");rng=np.random.default_rng(17)
    ids=rng.choice(len(rows),size=30,replace=False).tolist()
    images=[(rows[i][0],read_image(rows[i][1])) for i in ids]
    modes = [(name, views) for name, views in MODES if name in names]
    image_orders = [rng.permutation(len(images)).tolist() for _ in range(3)]
    method_orders = [rng.permutation(len(modes)).tolist() for _ in range(3)]
    save(dest/"protocol.json",dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,
         torchvision=torchvision.__version__,ultralytics=ultralytics.__version__,opencv=cv2.__version__,
         python=platform.python_version(),precision="FP32, TF32 off",image_ids=[x[0] for x in images],
         warmup_per_round=10,repetitions=3,batch=1,seed=17,image_orders=image_orders,fast_input=FAST_INPUT,
         method_order=[[tag(*modes[j]) for j in order] for order in method_orders]))
    records = defaultdict(list)
    parameters = {}
    for rep, method_order in enumerate(method_orders):
        for j in method_order:
            name, views = modes[j]
            key = tag(name, views)
            parameters[key], batch_records = timed_round(name, views, rep+1, images, image_orders[rep])
            records[key].extend(batch_records)
            save(dest / (key + "_raw.json"), records[key])
    output = []
    for name, views in modes:
        key = tag(name, views)
        times = np.array([r["ms"] for r in records[key]])
        output.append(dict(method=name,views=views,params=parameters[key],
                           median_ms=float(np.median(times)),p90_ms=float(np.quantile(times,.9)),
                           fps=float(1000/times.mean())))
    save(dest / "summary.json", output)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["evaluate","time"])
    parser.add_argument("--models",nargs="+",choices=sorted({name for name, _ in MODES}))
    parser.add_argument("--fast-input", action="store_true", help="Apply the same CUDA input preparation to every model")
    a=parser.parse_args()
    FAST_INPUT=a.fast_input
    cv2.setNumThreads(2);torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if a.stage == "time":
        benchmark(a.models or TIMED_MODELS)
    else:
        evaluate(a.models or [name for name, _ in MODES])
