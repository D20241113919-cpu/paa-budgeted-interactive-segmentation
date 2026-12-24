"""Model adapters preserving the frozen predictors' native interaction state."""
from __future__ import annotations
import copy, sys, time
import numpy as np
import torch
from .common import ROOT,verify
MODEL_INFO={
    "sam2-tiny":{"family":"SAM 2.1","pin":"de431c4043854a71d8101e17995dfe596bf101a5","threshold":0.0,
                 "train":"SA-V and licensed/internal data per SAM 2 documentation; full overlap unauditable."},
    "sam2-small":{"family":"SAM 2.1","pin":"ee5bba1d82bb8749febdf90f45e84b687142ba03","threshold":0.0,
                  "train":"SA-V and licensed/internal data per SAM 2 documentation; full overlap unauditable."},
    "simpleclick":{"family":"SimpleClick ViT-B","pin":"2f4efd2d9800732b7d509ac4343756e628bc91fe","threshold":.49,
                   "train":"COCO+LVIS, public checkpoint cocolvis_vit_base.pth"},
    "ritm":{"family":"RITM HRNet-18 IT-M","pin":"15f772053c09c797bfa70756ed121aa536f147fa","threshold":.50,
            "train":"COCO+LVIS, public checkpoint coco_lvis_h18_itermask.pth"},
}
class Model:
    def __init__(self,name,device="cpu",batch_size=1):
        self.name=name; self.device=torch.device(device); self.batch_size=batch_size
        if self.device.type=="cuda" and not torch.cuda.is_available():
            raise RuntimeError("No CUDA device; not substituting CPU for a CUDA run.")
        self.info=dict(MODEL_INFO[name])
    def sync(self):
        if self.device.type=="cuda":torch.cuda.synchronize(self.device)
        elif self.device.type=="mps":torch.mps.synchronize()
    def clock(self):
        self.sync();return time.perf_counter()
    def memory(self):
        return int(torch.cuda.max_memory_allocated(self.device)) if self.device.type=="cuda" else None
    def reset_memory(self):
        if self.device.type=="cuda":torch.cuda.reset_peak_memory_stats(self.device)
class SAM(Model):
    def __init__(self,name,device="cpu",batch_size=1):
        super().__init__(name,device,batch_size)
        from transformers import Sam2Model,Sam2Processor
        for f in ("model.safetensors","config.json","preprocessor_config.json"):
            self.info[f+"_sha256"]=verify(f"weights/{name}/{f}")
        d=ROOT/"weights"/name
        self.model,l=Sam2Model.from_pretrained(d,local_files_only=True,output_loading_info=True)
        if any(l.get(k) for k in ("missing_keys","mismatched_keys","unexpected_keys")):
            raise RuntimeError(l)
        self.model.to(self.device).eval()
        self.proc=Sam2Processor.from_pretrained(d,local_files_only=True)
        self.info["configuration"]="HF Sam2Processor; multimask at every step, highest native predicted IoU; full point history and immediate previous logits; threshold logit >0."
    def load(self,pil):
        self.wall_start=self.clock()
        prepared=self.proc(images=pil,return_tensors="pt")
        px=prepared["pixel_values"].to(self.device)
        self.size=prepared["original_sizes"]
        p=self.clock()
        self.emb=self.model.get_image_embeddings(px)
        t=self.clock()
        return {"image_preprocessing_s":p-self.wall_start,"image_encoder_s":t-p,
                "separated_image_encoder":True}
    def step_batch(self,histories,previous):
        B=len(histories);assert 0<B<=self.batch_size
        prior=torch.cat(previous,dim=0) if previous is not None else None
        t=self.clock()
        prompt=self.proc(original_sizes=self.size.repeat(B,1),
                        input_points=[[[[x,y] for x,y,_ in h]] for h in histories],
                        input_labels=[[[s for _,_,s in h]] for h in histories],
                        return_tensors="pt")
        inp={k:v.to(self.device) for k,v in prompt.items() if k!="original_sizes"}
        emb=[v.expand(B,*v.shape[1:]) for v in self.emb]
        a=self.clock()
        out=self.model(**inp,image_embeddings=emb,multimask_output=True,input_masks=prior)
        b=self.clock()
        idx=out.iou_scores[:,0].argmax(-1); ix=torch.arange(B,device=self.device)
        scores=out.iou_scores[ix,0,idx].detach().cpu().tolist()
        logits=out.pred_masks[ix,0,idx][:,None].contiguous()
        mids=self.proc.post_process_masks(logits[:,None].cpu(),prompt["original_sizes"])
        masks=[a[0,0].numpy().astype(bool,copy=False) for a in mids]
        c=self.clock()
        stats={"prompt_prep_s":a-t,"prompt_decoder_s":b-a,"mask_postprocessing_s":c-b,"batch":B,
               "calls":1,"end_to_end_batch_s":c-t}
        return [(m,logits[i:i+1],float(scores[i])) for i,m in enumerate(masks)],stats
class ISegm(Model):
    def __init__(self,name,device="cpu",batch_size=1):
        super().__init__(name,device,batch_size)
        # RITM and SimpleClick upstream both expose isegm; use one per process.
        for k in list(sys.modules):
            if "isegm"==k or k.startswith("isegm."):
                raise RuntimeError("Start each SimpleClick/RITM job in a fresh process")
        sys.path.insert(0,str(ROOT/"source"/name))
        from isegm.utils.serialization import load_model
        from isegm.inference.predictors import get_predictor
        from isegm.inference.clicker import Click,Clicker
        self.Click,self.Clicker=Click,Clicker
        if name=="simpleclick":
            from isegm.model.modeling.pos_embed import interpolate_pos_embed_inference
            from isegm.model.modeling.transformer_helper.cross_entropy_loss import CrossEntropyLoss,cross_entropy
            f="weights/cocolvis_vit_base.pth"
            self.info["weights_sha256"]=verify(f)
            with torch.serialization.safe_globals([CrossEntropyLoss,cross_entropy]):
                w=torch.load(ROOT/f,map_location="cpu",weights_only=True)
            assert w["config"]["class"]=="isegm.model.is_plainvit_model.PlainVitModel"
            net=load_model(w["config"],False)
            net.load_state_dict(w["state_dict"],strict=True)
            net.to(self.device).eval()
            interpolate_pos_embed_inference(net.backbone,(448,448),self.device)
            self.zoom=dict(skip_clicks=-1,target_size=(448,448))
            self.info["configuration"]="NoBRS, fixed 448×448 ZoomIn, flip, p>.49; exact checked author architecture and original setup"
        else:
            f="weights/coco_lvis_h18_itermask.pth"
            self.info["weights_sha256"]=verify(f)
            w=torch.load(ROOT/f,map_location="cpu",weights_only=True)
            assert w["config"]["class"].endswith(".HRNetModel"),w["config"]["class"]
            net=load_model(w["config"])
            net.load_state_dict(w["state_dict"],strict=True)
            net.to(self.device).eval()
            self.zoom=dict(skip_clicks=1,target_size=400)
            self.info["configuration"]="NoBRS, flip, p>.50, author/RClicks zoom target 400 (600 DAVIS), actual RGB+previous-mask forward and full click list"
        assert bool(net.with_prev_mask)
        self.net=net
        self.threshold=self.info["threshold"]
        self.predictor=get_predictor(net,"NoBRS",self.device,prob_thresh=self.threshold,zoom_in_params=self.zoom)
        self.get_predictor=get_predictor
        self.forward_calls=0
        self.hook=self.net.register_forward_hook(self._count)
    def _count(self,*_):
        self.forward_calls+=1
    def load(self,pil,dataset=None):
        if self.name=="ritm":
            newtarget=600 if dataset=="davis" else 400
            oldtarget=self.zoom["target_size"]
            if newtarget!=oldtarget:
                self.zoom=dict(skip_clicks=1,target_size=newtarget)
                self.predictor=self.get_predictor(self.net,"NoBRS",self.device,prob_thresh=self.threshold,zoom_in_params=self.zoom)
        self.image=np.asarray(pil).copy()
        self.initial_snapshot=None
        # RITM/SimpleClick condition the joint network on RGB and mask each click.
        return {"image_preprocessing_s":0.,"image_encoder_s":None,"separated_image_encoder":False}
    def _clicker(self,h):
        return self.Clicker(init_clicks=[self.Click(is_positive=bool(s),coords=(y,x)) for x,y,s in h])
    def _restore(self,state):
        self.predictor.set_states(copy.deepcopy(state))
        z=self.predictor.zoom_in
        if z is not None and z._roi_image is not None:
            z._roi_image=z._roi_image.to(self.device)
    def step(self,history,save_first=False,reset=False):
        t=self.clock()
        if reset:self.predictor.set_input_image(self.image)
        x=self._clicker(history)
        a=self.clock()
        last=self.forward_calls
        pr=self.predictor.get_prediction(x)
        b=self.clock()
        m=pr>self.threshold
        score=float(pr[m].mean()) if m.any() else 0.
        c=self.clock()
        snapshot=copy.deepcopy(self.predictor.get_states()) if save_first else None
        return m,score,snapshot,{"prompt_prep_s":a-t,"joint_predictor_s":b-a,"mask_postprocessing_s":c-b,
                                  "prompt_decoder_s":None,"end_to_end_batch_s":c-t,"calls":self.forward_calls-last,"batch":1}

