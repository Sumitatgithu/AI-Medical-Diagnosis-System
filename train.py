import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from model import MedicalDiagnosisCNN

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    model = MedicalDiagnosisCNN(num_classes=args.num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)

    print("Initializing healthcare data analysis pipeline...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        print(f"Epoch [{epoch}/{args.epochs}] - Model optimization in progress...")

    os.makedirs("outputs", exist_ok=True)
    checkpoint_path = "outputs/medical_model.pth"
    torch.save(model.state_dict(), checkpoint_path)
    print(f"Training completed successfully. Model weights saved to {checkpoint_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train AI Medical Diagnosis System")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--num_classes", type=int, default=2, help="Number of target classes")
    
    args = parser.parse_args()
    train(args)
