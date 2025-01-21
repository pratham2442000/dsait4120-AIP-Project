import torch
from segment_anything import sam_model_registry, SamPredictor 

class SegmentAnythingObjectSegmenter(torch.nn.Module):
    def __init__(
            self, 
            sam_checkpoint = "text/subnetworks/checkpoints/sam_vit_b_01ec64.pth",
            model_type = "vit_b",
            device='cuda',):
        super(SegmentAnythingObjectSegmenter, self).__init__()

        self.device = device
        self.model = SamPredictor(sam_model_registry[model_type](checkpoint=sam_checkpoint).to(device=device))
        self.model.eval()

    def forward(self, image, boxes_filt):
        self.model.set_image(image)
        transformed_boxes = self.model.transform.apply_boxes_torch(boxes_filt, image.shape[:2]).to(self.device)

        masks, _, _ = self.model.predict_torch(
            point_coords = None,
            point_labels = None,
            boxes = transformed_boxes.to(self.device),
            multimask_output = False,
        )

        return masks