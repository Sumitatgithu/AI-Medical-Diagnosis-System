import argparse
import torch
import torch.nn.functional as F
from model import MedicalDiagnosisCNN
from utils import get_transforms, load_image

def predict(image_path: str, weights_path: str = None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MedicalDiagnosisCNN(num_classes=2)
    
    if weights_path and torch.cuda.is_available():
        model.load_state_dict(torch.load(weights_path, map_location=device))
    
    model.to(device)
    model.eval()

    _, val_transform = get_transforms()
    image_tensor = load_image(image_path, transform=val_transform).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    categories = ["Normal / Unaffected", "Pathology Detected"]
    print("
================ DIAGNOSTIC REPORT ================")
    print(f"Predicted Diagnosis: {categories[predicted.item()]}")
    print(f"Confidence Level:   {confidence.item() * 100:.2f}%")
    print("====================================================
")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Medical Diagnosis Inference")
    parser.add_argument("--image", type=str, required=True, help="Path to input medical image")
    parser.add_argument("--weights", type=str, default=None, help="Path to model weights")
    
    args = parser.parse_args()
    predict(args.image, args.weights)
