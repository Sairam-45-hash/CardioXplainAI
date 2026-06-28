from pathlib import Path
from typing import Dict, Optional
import numpy as np
import torch
import torch.nn.functional as F

from .visualization import plot_attention_summary, plot_ecg_with_heatmap


class TCNGradCAM:
    def __init__(self, model):
        self.model = model
        self.activations = None
        self.gradients = None
        self.hook_handles = []
        target_layer = self.model.tcn.network[-1]
        self.hook_handles.append(target_layer.register_forward_hook(self._forward_hook))
        self.hook_handles.append(target_layer.register_full_backward_hook(self._backward_hook))

    def _forward_hook(self, module, inputs, output):
        self.activations = output.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def remove(self):
        for h in self.hook_handles:
            h.remove()

    def generate(self, segment: np.ndarray, target_class: Optional[int] = None, device: Optional[torch.device] = None) -> Dict:
        device = device or next(self.model.parameters()).device
        self.model.eval()
        x = torch.tensor(segment, dtype=torch.float32, device=device).unsqueeze(0)
        self.model.zero_grad(set_to_none=True)
        logits, alpha = self.model(x, return_attention=True)
        prob = torch.softmax(logits, dim=1)
        if target_class is None:
            target_class = int(prob.argmax(dim=1).item())
        score = logits[:, target_class].sum()
        score.backward()
        acts = self.activations
        grads = self.gradients
        weights = grads.mean(dim=2, keepdim=True)
        cam = (weights * acts).sum(dim=1)
        cam = F.relu(cam)
        cam = cam.squeeze(0)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        cam_np = cam.detach().cpu().numpy()
        cam_np = np.interp(np.linspace(0, 1, len(segment)), np.linspace(0, 1, len(cam_np)), cam_np)
        return {
            "gradcam": cam_np,
            "alpha": alpha.detach().cpu().numpy().squeeze(0),
            "target_class": target_class,
            "probabilities": prob.detach().cpu().numpy().squeeze(0),
        }


def explain_sample(model, segment: np.ndarray, class_names, out_dir: str, sample_id: str = "sample", target_class: Optional[int] = None, dpi: int = 600):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    cam = TCNGradCAM(model)
    result = cam.generate(segment, target_class)
    cam.remove()
    pred_name = class_names[result["target_class"]]
    conf = result["probabilities"][result["target_class"]]
    plot_ecg_with_heatmap(segment, result["gradcam"], f"Grad-CAM ECG Saliency: {pred_name} ({conf:.3f})", str(Path(out_dir) / f"{sample_id}_gradcam.png"), dpi=dpi)
    plot_attention_summary(result["alpha"], str(Path(out_dir) / f"{sample_id}_attention.png"), dpi=dpi)
    np.save(Path(out_dir) / f"{sample_id}_gradcam.npy", result["gradcam"])
    np.save(Path(out_dir) / f"{sample_id}_attention_alpha.npy", result["alpha"])
    return result
