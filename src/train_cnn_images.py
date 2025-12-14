import os
import random
import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from torchvision.models import resnet18
try:
    from torchvision.models import ResNet18_Weights
    _HAS_WEIGHTS_ENUM = True
except Exception:
    _HAS_WEIGHTS_ENUM = False

from torch.utils.data import DataLoader

IMG_DIR = "Data/images_original"
BATCH_SIZE = 16
EPOCHS = 15
LR = 1e-4
NUM_CLASSES = 10
SEED = 42
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
seed_everything(SEED)

def compute_dataset_mean_std(img_dir, resize=(224,224), batch_size=64, num_workers=0):
    tf = T.Compose([
        T.Resize(resize),
        T.Grayscale(num_output_channels=1),
        T.ToTensor()
    ])
    ds = torchvision.datasets.ImageFolder(img_dir, transform=tf)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    s_sum = 0.0
    s_sumsq = 0.0
    n_pixels_total = 0
    for imgs, _ in dl:
        B = imgs.size(0)
        pixels = imgs.numel() / B
        n_pixels_total += B * pixels
        s_sum += imgs.sum().item()
        s_sumsq += (imgs ** 2).sum().item()
    mean = s_sum / n_pixels_total
    var = s_sumsq / n_pixels_total - mean ** 2
    std = np.sqrt(var)
    return [float(mean)], [float(std)]

norm_path = os.path.join(MODEL_DIR, "data_norm.pth")
if os.path.exists(norm_path):
    saved = torch.load(norm_path, map_location="cpu")
    mean_, std_ = saved["mean"], saved["std"]
else:
    mean_, std_ = compute_dataset_mean_std(IMG_DIR, resize=(224,224), batch_size=64, num_workers=0)
    torch.save({"mean": mean_, "std": std_}, norm_path)

train_tf = T.Compose([
    T.Resize((224, 224)),
    T.Grayscale(num_output_channels=1),
    T.ToTensor(),
    T.Normalize(mean_, std_)
])
val_tf = T.Compose([
    T.Resize((224, 224)),
    T.Grayscale(num_output_channels=1),
    T.ToTensor(),
    T.Normalize(mean_, std_)
])

dataset = torchvision.datasets.ImageFolder(IMG_DIR, transform=train_tf)
torch.save(dataset.class_to_idx, os.path.join(MODEL_DIR, "class_to_idx.pth"))

train_size = int(0.7 * len(dataset))
val_size = len(dataset) - train_size
train_ds, val_ds = torch.utils.data.random_split(
    dataset, [train_size, val_size],
    generator=torch.Generator().manual_seed(SEED)
)
val_ds.dataset.transform = val_tf

num_workers = 4 if torch.cuda.is_available() else 0
pin_memory = True if torch.cuda.is_available() else False

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if _HAS_WEIGHTS_ENUM:
    weights = ResNet18_Weights.IMAGENET1K_V1
    pretrained_model = resnet18(weights=weights)
    model = resnet18(weights=weights)
else:
    pretrained_model = resnet18(pretrained=True)
    model = resnet18(pretrained=True)

orig_conv1 = pretrained_model.conv1

new_conv1 = nn.Conv2d(
    1, orig_conv1.out_channels,
    kernel_size=orig_conv1.kernel_size,
    stride=orig_conv1.stride,
    padding=orig_conv1.padding,
    bias=(orig_conv1.bias is not None)
)

with torch.no_grad():
    new_conv1.weight.data = orig_conv1.weight.data.mean(dim=1, keepdim=True).clone()
    if orig_conv1.bias is not None:
        new_conv1.bias.data = orig_conv1.bias.data.clone()

model.conv1 = new_conv1
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

checkpoint_path = os.path.join(MODEL_DIR, "checkpoint.pth")
start_epoch = 1
best_val_acc = 0.0
if os.path.exists(checkpoint_path):
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])
    start_epoch = ckpt.get("epoch", 1) + 1
    best_val_acc = ckpt.get("best_val_acc", 0.0)

for epoch in range(start_epoch, EPOCHS + 1):
    model.train()
    train_loss = 0.0
    for imgs, labels in train_dl:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad()
        preds = model(imgs)
        loss = criterion(preds, labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * imgs.size(0)
    train_loss /= len(train_dl.dataset)

    model.eval()
    correct, total = 0, 0
    val_loss = 0.0
    with torch.no_grad():
        for imgs, labels in val_dl:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            preds = model(imgs)
            loss = criterion(preds, labels)
            val_loss += loss.item() * imgs.size(0)
            correct += (preds.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    val_loss /= len(val_dl.dataset)
    val_acc = correct / total
    print(f"Epoch {epoch}/{EPOCHS} - train_loss: {train_loss:.4f} - val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f}")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), os.path.join(MODEL_DIR, "best_cnn_model.pth"))

    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "best_val_acc": best_val_acc,
        "mean_std": {"mean": mean_, "std": std_}
    }, checkpoint_path)

torch.save(model.state_dict(), os.path.join(MODEL_DIR, "cnn_model.pth"))
if not os.path.exists(os.path.join(MODEL_DIR, "best_cnn_model.pth")):
    torch.save(model.state_dict(), os.path.join(MODEL_DIR, "best_cnn_model.pth"))

print("Training finished. Models and checkpoint saved in", MODEL_DIR)

