import torch
import torchvision
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

# === VOC classes ===
VOC_CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]

# === Load Model ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = fasterrcnn_mobilenet_v3_large_320_fpn(pretrained=False)  # must match training
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, len(VOC_CLASSES))
model.load_state_dict(torch.load("fasterrcnn_pascal_voc.pth", map_location=device))
model.to(device)
model.eval()

# === Load Image ===
image_path = r"C:\Users\Saud Masood Khan\Desktop\New folder (3)\2011_000559.jpg"
image = Image.open(image_path).convert("RGB")
transform = transforms.ToTensor()
img_tensor = transform(image).unsqueeze(0).to(device)

# === Run Inference ===
with torch.no_grad():
    outputs = model(img_tensor)

# === Extract Results ===
boxes = outputs[0]['boxes']
labels = outputs[0]['labels']
scores = outputs[0]['scores']

# === Plot Results ===
fig, ax = plt.subplots(1, figsize=(12, 8))
ax.imshow(image)

for i, box in enumerate(boxes):
    if scores[i] > 0.5:  # confidence threshold
        x1, y1, x2, y2 = box.cpu()
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                 linewidth=2, edgecolor="red", facecolor="none")
        ax.add_patch(rect)

        label_text = f"{VOC_CLASSES[labels[i]]}: {scores[i]:.2f}"
        ax.text(x1, y1 - 5, label_text, color="yellow", fontsize=10, weight="bold",
                bbox=dict(facecolor="black", alpha=0.5, edgecolor="none"))

plt.axis("off")
plt.show()
