import torchvision.transforms as transforms
from PIL import Image
import torch

def get_transforms(image_size: int = 224):
    """
    Returns preprocessing and data augmentation pipelines for medical images.
    """
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    return train_transform, val_transform

def load_image(image_path: str, transform=None):
    """
    Helper function to load and preprocess a single diagnostic image.
    """
    image = Image.open(image_path).convert("RGB")
    if transform:
        image = transform(image)
    return image.unsqueeze(0)
