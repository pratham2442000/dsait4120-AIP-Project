import torch
import groundingdino
import groundingdino.datasets.transforms as T
from groundingdino.models import build_model
from groundingdino.util import box_ops
from groundingdino.util.slconfig import SLConfig
from groundingdino.util.utils import clean_state_dict, get_phrases_from_posmap

class GroundingDINOTextObjectDetector(torch.nn.Module):
    def __init__(
            self, 
            model_config_path='text/subnetworks/checkpoints/GroundingDINO_SwinT_OGC.py',
            model_checkpoint_path='text/subnetworks/checkpoints/groundingdino_swint_ogc.pth',
            device='cuda',
            box_threshold = 0.3,
            text_threshold = 0.3):
        super(GroundingDINOTextObjectDetector, self).__init__()

        args = SLConfig.fromfile(model_config_path)
        args.device = device
        self.model = build_model(args)
        checkpoint = torch.load(model_checkpoint_path, map_location="cpu")
        self.model.load_state_dict(clean_state_dict(checkpoint["model"]), strict=False)
        self.model.eval()
        self.model.to(device)
    
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold

    def forward(self, image, det_prompt):
        if not det_prompt.ends_with('.'):
            det_prompt += '.'

        with torch.no_grad():
            outputs = self.model(image[None], captions=[det_prompt])

        # Get top 900 boxes
        logits = outputs["pred_logits"].cpu().sigmoid()[0]  # (nq, 256)
        boxes = outputs["pred_boxes"].cpu()[0]  # (nq, 4)

        # filter output by box threshold
        logits_filt = logits.clone()
        boxes_filt = boxes.clone()
        filt_mask = logits_filt.max(dim=1)[0] > self.box_threshold
        logits_filt = logits_filt[filt_mask]  # num_filt, 256
        boxes_filt = boxes_filt[filt_mask]  # num_filt, 4

        # filter output by text threshold
        tokenlizer = self.model.tokenizer
        tokenized = tokenlizer(det_prompt)
        
        pred_phrases = []
        logits_filt_item = []
        for logit, box in zip(logits_filt, boxes_filt):
            pred_phrase = get_phrases_from_posmap(logit > self.text_threshold, tokenized, tokenlizer)
            logits_filt_item.append(logit.max().item())
            pred_phrases.append(pred_phrase + f"({str(logit.max().item())[:4]})")

        return boxes_filt, pred_phrases