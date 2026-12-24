import torch
import torch.nn as nn
import segmentation_models_pytorch as smp


class LightweightSegDetModel(nn.Module):
    def __init__(self, encoder: str = "mobilenet_v2", decoder: str = "Unet"):
        super().__init__()
        if decoder == "FPN":
            self.seg = smp.FPN(encoder_name=encoder, encoder_weights="imagenet", classes=1)
        else:
            self.seg = smp.Unet(encoder_name=encoder, encoder_weights="imagenet", classes=1)

    def forward(self, x: torch.Tensor):
        mask_logits = self.seg(x)
        probs = torch.sigmoid(mask_logits).flatten(2)
        k = max(1, probs.shape[-1] // 200)
        topk_mean = probs.topk(k, dim=-1).values.mean(dim=-1)
        det_logit = torch.logit(topk_mean.clamp(1e-4, 1.0 - 1e-4))
        return mask_logits, det_logit
