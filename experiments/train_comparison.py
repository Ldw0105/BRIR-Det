"""Train one COCO-initialized comparison using the project split and square half-scale augmentation."""
import argparse
from copy import deepcopy
import json
from common import OUT, PACKAGE, SPLIT
import cv2
import torch
import ultralytics
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.data.dataset import YOLODataset
import ultralytics.data.augment as aug
from training.detector_inputs import DeterministicHalfScale, install
from training.train_boundary_refinement import IdentityAugmentation

class Comparison:
    @property
    def accumulate(self):
        return self._accumulation

    @accumulate.setter
    def accumulate(self, value):
        # Match the full effective batch also during the upstream warmup ramp.
        self._accumulation = max(1, round(self.args.nbs / self.args.batch))

    def build_dataset(self, img_path, mode="train", batch=None):
        ds = YOLODataset(img_path=img_path, imgsz=self.args.imgsz, batch_size=batch,
                         augment=mode=="train", hyp=self.args, rect=False, cache="ram" if self.args.cache == "ram" else False,
                         single_cls=True, data=self.data, prefix=mode + ": ")
        if mode=="train" and self.args.cache == "ram":
            cached_load = ds.load_image
            def load_copy(*args, **kwargs):
                image, original, resized = cached_load(*args, **kwargs)
                return image.copy(), original, resized
            ds.load_image = load_copy
        if mode=="train":
            self.half_scale = DeterministicHalfScale(fold=1)
            install(ds, self.half_scale)
        return ds

    def validate(self):
        original=self.amp
        self.amp=False
        try:
            return super().validate()
        finally:
            self.amp=original

class YoloComparison(Comparison, DetectionTrainer):
    pass


def configure(t):
    if t.args.cache == "ram":
        from training.detector_inputs import OrderedPrefetch
        t.train_loader = OrderedPrefetch(t.train_loader)
    if t.amp:
        t.scaler=torch.amp.GradScaler("cuda",init_scale=32.,growth_interval=1000000000)

def epoch_start(t):
    t.half_scale.epoch=t.epoch+1

def save_final(t):
    if t.epoch+1 == t.epochs and not (t.save_dir/"epoch100_fp32.pt").exists():
        torch.save({"model":deepcopy(t.ema.ema).cpu().float().eval(),"epoch":t.epoch+1},t.save_dir/"epoch100_fp32.pt")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("model",choices=["yolov8s"])
    parser.add_argument("--batch",type=int,required=True)
    parser.add_argument("--resume",action="store_true")
    a=parser.parse_args()
    assert ultralytics.__version__ == "8.3.221"
    assert 16%a.batch==0
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    aug.Albumentations=IdentityAugmentation
    cfg=json.loads((PACKAGE/"training/detector_recipe.json").read_text())
    cfg.pop("compile",None)
    cfg.update(model=str(PACKAGE/"weights/pretrained"/(a.model+".pt")),data=str(SPLIT/"data.yaml"),
               project=str(OUT/"runs"),name=a.model, device="0", workers=0, batch=a.batch,
               plots=False, save_json=False, verbose=False, nbs=16, exist_ok=True)
    if a.resume:
        cfg["resume"]=str(OUT/"runs"/a.model/"weights/last.pt")
    trainer=YoloComparison(overrides=cfg)
    trainer.add_callback("on_train_start",configure)
    trainer.add_callback("on_train_epoch_start",epoch_start)
    trainer.add_callback("on_fit_epoch_end",save_final)
    trainer.train()

if __name__=="__main__":
    main()
