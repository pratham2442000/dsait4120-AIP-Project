import clip
import numpy as np
import torch
import torchvision.transforms as transforms

from text.subnetworks.ghiasi_img_transformer import GhiasiImgTransformer
from text.subnetworks.clip_text_embedding_transformer import ClipTextEmbeddingTransformer

class FastTextStyleTransfer():
    def __init__(self, device):
        self.device = device

        self.image_transforms = transforms.Compose([transforms.ToTensor()])

        self.img_transformer = GhiasiImgTransformer()
        self.img_transformer.to(device)
        self.img_transformer.requires_grad_(False)

        self.embedding_transformer = ClipTextEmbeddingTransformer()
        self.embedding_transformer.to(device)
        self.embedding_transformer.requires_grad_(True)

        self.clip_text_embedder, _ = clip.load('ViT-B/32', device, jit=False)
        self.clip_text_embedder.to(device)
        self.clip_text_embedder.requires_grad_(False)

    def perform_transfer(self, content_image, text):
        content_image_tensor = self.image_transforms(np.array(content_image))[:3, :, :].to(self.device)

        with torch.no_grad():
            tokenized_text = clip.tokenize([text]).to(self.device)
            text_embeddings = self.clip_text_embedder.encode_text(tokenized_text).detach()
            text_embeddings = text_embeddings.mean(axis=0, keepdim=True)
            text_embeddings = text_embeddings.type(torch.float32)
            text_embeddings /= text_embeddings.norm(dim=-1, keepdim=True)

            style_embedding = self.embedding_transformer(text_embeddings)
            new_image = self.img_transformer(content_image_tensor, style_embedding)
        
        pil_image = transforms.functional.to_pil_image(new_image.squeeze())
        
        return pil_image