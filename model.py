import torch
import torch.nn as nn
import torchvision.models as models

class MedicalDiagnosisCNN(nn.Module):
    """
    Deep Learning Architecture for Automated Medical Image Analysis.
    Leverages a fine-tuned ResNet backbone tailored for healthcare diagnostics.
    """
    def __init__(self, num_classes: int = 2, pretrained: bool = True):
        super(MedicalDiagnosisCNN, self).__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet50(weights=weights)
        
        # Replace the final classification layer for healthcare categories
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

if __name__ == "__main__":
    model = MedicalDiagnosisCNN(num_classes=2)
    sample_input = torch.randn(2, 3, 224, 224)
    output = model(sample_input)
    print("Model initialized successfully. Output shape:", output.shape)
