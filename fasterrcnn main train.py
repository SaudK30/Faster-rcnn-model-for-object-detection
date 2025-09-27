import os
import random
import torch
import torchvision
import time
from torch.utils.data import Dataset, DataLoader, Subset
from PIL import Image
import xml.etree.ElementTree as ET
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as F
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
import numpy as np

# === CONFIG ===
dataset_path = r"C:\Users\Saud Masood Khan\Desktop\faster-rcnn\VOC2012_train_val"
images_dir = os.path.join(dataset_path, "JPEGImages")
ann_dir = os.path.join(dataset_path, "Annotations")
num_epochs = 50
batch_size = 4
learning_rate = 0.005

# Pascal VOC classes
label_dict = {
    'aeroplane': 1, 'bicycle': 2, 'bird': 3, 'boat': 4, 'bottle': 5,
    'bus': 6, 'car': 7, 'cat': 8, 'chair': 9, 'cow': 10, 'diningtable': 11,
    'dog': 12, 'horse': 13, 'motorbike': 14, 'person': 15, 'pottedplant': 16,
    'sheep': 17, 'sofa': 18, 'train': 19, 'tvmonitor': 20
}

# === Dataset Class ===
class VOCDataset(Dataset):
    def __init__(self, ids, img_dir, ann_dir):
        self.ids = ids
        self.img_dir = img_dir
        self.ann_dir = ann_dir

    def __getitem__(self, idx):
        img_id = self.ids[idx]
        img = Image.open(os.path.join(self.img_dir, f"{img_id}.jpg")).convert("RGB")
        ann = ET.parse(os.path.join(self.ann_dir, f"{img_id}.xml")).getroot()

        boxes, labels = [], []
        for obj in ann.findall("object"):
            name = obj.find("name").text
            if name not in label_dict:
                continue
            labels.append(label_dict[name])
            bndbox = obj.find("bndbox")
            xmin = float(bndbox.find("xmin").text)
            ymin = float(bndbox.find("ymin").text)
            xmax = float(bndbox.find("xmax").text)
            ymax = float(bndbox.find("ymax").text)
            boxes.append([xmin, ymin, xmax, ymax])

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        target = {"boxes": boxes, "labels": labels}

        return F.to_tensor(img), target

    def __len__(self):
        return len(self.ids)

# === Prepare Dataset ===
all_ids = [os.path.splitext(f)[0] for f in os.listdir(images_dir) if f.endswith(".jpg")]
random.shuffle(all_ids)

# use all images for training and keep 1000 for validation
train_ids = all_ids[:-3400]   # all except last 1000
val_ids = all_ids[-3400:]     # last 1000 for validation

train_dataset = VOCDataset(train_ids, images_dir, ann_dir)
val_dataset = VOCDataset(val_ids, images_dir, ann_dir)

print(f"✅ Using reduced dataset: train={len(train_dataset)}, val={len(val_dataset)}")

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=lambda x: tuple(zip(*x)))
val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, collate_fn=lambda x: tuple(zip(*x)))

# === Model ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = fasterrcnn_mobilenet_v3_large_320_fpn(pretrained=True)
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, len(label_dict) + 1)
model.to(device)

# === Optimizer ===
params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.SGD(params, lr=learning_rate, momentum=0.9, weight_decay=0.0005)

# === Training Loop ===
for epoch in range(num_epochs):
    start_time = time.time()
    model.train()
    total_loss = 0
    for i, (images, targets) in enumerate(train_loader, 1):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        total_loss += losses.item()
        if i % 50 == 0:
            print(f"Epoch {epoch+1} | Batch {i}/{len(train_loader)} | Loss: {losses.item():.4f} | RunningTotal: {total_loss:.4f}")

    epoch_time = time.time() - start_time
    print(f"⏱️ Time taken for Epoch {epoch+1}: {epoch_time:.2f} sec")

    torch.save(model.state_dict(), "fasterrcnn_pascal_voc.pth")
    print(f"✅ Epoch {epoch+1} finished, model saved.")

    # === Evaluation after each epoch (Precision/Recall/F1 only) ===
    model.eval()
    epoch_preds, epoch_targets = [], []
    with torch.no_grad():
        for images, targets in val_loader:
            images = [img.to(device) for img in images]
            outputs = model(images)

            for output, target in zip(outputs, targets):
                true_labels = target['labels'].cpu().numpy()
                epoch_targets.extend(true_labels)

                scores = output['scores'].cpu().numpy()
                pred_labels = output['labels'].cpu().numpy()
                keep = scores > 0.5
                pred_labels = pred_labels[keep]

                epoch_preds.extend(pred_labels)

    min_len = min(len(epoch_preds), len(epoch_targets))
    epoch_preds = epoch_preds[:min_len]
    epoch_targets = epoch_targets[:min_len]

    precision = precision_score(epoch_targets, epoch_preds, average="weighted", zero_division=0)
    recall = recall_score(epoch_targets, epoch_preds, average="weighted", zero_division=0)
    f1 = f1_score(epoch_targets, epoch_preds, average="weighted", zero_division=0)

    print(f"📊 Epoch {epoch+1} Metrics: Precision={precision:.4f} | Recall={recall:.4f} | F1={f1:.4f}")

# === Final Evaluation after all epochs (Confusion Matrix only) ===
model.eval()
all_preds, all_targets = [], []
with torch.no_grad():
    for images, targets in val_loader:
        images = [img.to(device) for img in images]
        outputs = model(images)

        for output, target in zip(outputs, targets):
            true_labels = target['labels'].cpu().numpy()
            all_targets.extend(true_labels)

            scores = output['scores'].cpu().numpy()
            pred_labels = output['labels'].cpu().numpy()
            keep = scores > 0.5
            pred_labels = pred_labels[keep]

            all_preds.extend(pred_labels)

min_len = min(len(all_preds), len(all_targets))
all_preds = all_preds[:min_len]
all_targets = all_targets[:min_len]

cm = confusion_matrix(all_targets, all_preds, labels=list(range(1, len(label_dict)+1)))

print("\n📊 Final Confusion Matrix after Training:\n", cm)

# === Plot Confusion Matrix ===
import matplotlib.pyplot as plt
import seaborn as sns

classes = list(label_dict.keys())
plt.figure(figsize=(14, 12))
sns.heatmap(cm, annot=False, fmt="d", cmap="Blues",
            xticklabels=classes, yticklabels=classes)

plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix (Pascal VOC Classes)")
plt.tight_layout()
plt.show()
