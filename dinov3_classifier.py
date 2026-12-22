import os

import torch

REPO_DIR = os.environ.get("DINOV3_REPO_DIR", "D:/dinov3/dinov3/")
WEIGHTS_PATH = os.environ.get("DINOV3_WEIGHTS", "D:/sas_final_project/weights/dinov3_vits16_pretrain_lvd1689m.pth")
FEATURE_DIM = 384


def build_classifier(in_dim: int = FEATURE_DIM, hidden_dim: int = 512, num_classes: int = 200, dropout: float = 0.5):
    return torch.nn.Sequential(
        torch.nn.LayerNorm(in_dim),
        torch.nn.Linear(in_dim, hidden_dim),
        torch.nn.GELU(),
        torch.nn.Dropout(dropout),
        torch.nn.Linear(hidden_dim, num_classes),
    )


def load_backbone(repo_dir: str = REPO_DIR, weights_path: str = WEIGHTS_PATH):
    backbone = torch.hub.load(repo_dir, "dinov3_vits16", source="local", weights=weights_path)
    for p in backbone.parameters():
        p.requires_grad = False
    return backbone.eval()


class DINOv3ViTs16(torch.nn.Module):
    def __init__(
        self,
        repo_dir: str = REPO_DIR,
        weights_path: str = WEIGHTS_PATH,
        num_classes: int = 200,
        freeze_backbone: bool = True,
        hidden_dim: int = 512,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.freeze_backbone = freeze_backbone
        self.backbone = load_backbone(repo_dir, weights_path)
        if not freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = True
        self.classifier = build_classifier(FEATURE_DIM, hidden_dim, num_classes, dropout)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.extract_features(x) if self.freeze_backbone else self.backbone(x)
        return self.classifier(feats)


if __name__ == "__main__":
    # quick test to verify the model can be instantiated and run a forward pass
    model = DINOv3ViTs16(REPO_DIR, WEIGHTS_PATH).eval()
    dummy_input = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        print(f"Feature shape: {model.extract_features(dummy_input).shape}")
        print(f"Output shape: {model(dummy_input).shape}")
