import streamlit as st
import torch
import timm
import numpy as np
from PIL import Image
import os
from torchvision import transforms
from pytorch_grad_cam import EigenCAM
import cv2
from huggingface_hub import hf_hub_download

# -----------------------
# CONFIG
# -----------------------
classes = ["No_Wildfire", "Wildfire"]
num_classes = len(classes)
device = "cpu"
st.set_page_config(page_title="Wildfire Detection Demo", layout="centered")

# -----------------------
# MODEL PATH
# -----------------------
MODEL_PATH = hf_hub_download(
    repo_id="Vaak/Swin-fireVit-project",
    filename="model.pth",
    repo_type="model",
)

# -----------------------
# LOAD MODEL
# -----------------------
@st.cache_resource
def load_model():
    model = timm.create_model(
        "swin_small_patch4_window7_224",
        pretrained=False,
        num_classes=num_classes
    )

    state_dict = torch.load(MODEL_PATH, map_location=device)

    # Fix for DataParallel prefix if needed
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            new_state_dict[k[7:]] = v  # remove "module." prefix
        else:
            new_state_dict[k] = v

    model.load_state_dict(new_state_dict, strict=False)  # strict=False ignores missing/unexpected keys

    model.to(device)
    model.eval()
    return model
# -----------------------
# TRANSFORMS
# -----------------------
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.2968, 0.3484, 0.2530],
        [0.1433, 0.1253, 0.1224]
    )
])

# -----------------------
# PREDICT FUNCTION
# -----------------------
def predict_image(model, image):
    image = val_transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        probs = torch.softmax(outputs, dim=1)
        pred_idx = torch.argmax(outputs, dim=1).item()

    return classes[pred_idx], probs.cpu().numpy()

# -----------------------
# CUSTOM HEATMAP
# -----------------------
def generate_custom_heatmap(model, img, val_transform, classes, grid_size=16):
    input_tensor = val_transform(img).unsqueeze(0).to(device)
    rgb_img = np.array(img.resize((224, 224))).astype(np.float32) / 255.0

    target_layers = [model.layers[-1].blocks[-1].norm2]
    cam = EigenCAM(model=model, target_layers=target_layers)
    grayscale_cam = cam(input_tensor=input_tensor)[0]

    # Custom grid heatmap
    h, w = grayscale_cam.shape
    block_h, block_w = h // grid_size, w // grid_size
    custom_heatmap = np.zeros_like(grayscale_cam)

    for i in range(grid_size):
        for j in range(grid_size):
            y0, y1 = i * block_h, (i + 1) * block_h
            x0, x1 = j * block_w, (j + 1) * block_w
            block_value = grayscale_cam[y0:y1, x0:x1].mean()
            custom_heatmap[y0:y1, x0:x1] = block_value ** 0.45

    # Normalize
    custom_heatmap = (custom_heatmap - custom_heatmap.min()) / (custom_heatmap.max() - custom_heatmap.min() + 1e-8)

    # Convert to color
    heatmap_color = cv2.applyColorMap(np.uint8(255 * custom_heatmap), cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    # Overlay grid lines
    border_width = 1
    for i in range(grid_size):
        for j in range(grid_size):
            y0, y1 = i * block_h, (i + 1) * block_h
            x0, x1 = j * block_w, (j + 1) * block_w
            if j > 0:
                heatmap_color[y0:y1, x0:x0 + border_width] = 0
            if i > 0:
                heatmap_color[y0:y0 + border_width, x0:x1] = 0

    overlay = 0.9 * rgb_img + 0.3 * (heatmap_color / 255.0)
    overlay = np.clip(overlay, 0, 1)

    # Prediction
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        pred_idx = torch.argmax(outputs, dim=1).item()

    pred_class = classes[pred_idx]
    prob = float(probs[0][pred_idx].cpu().numpy())

    return overlay, pred_class, prob

# -----------------------
# STREAMLIT APP
# -----------------------
st.title("Wildfire Detection — Swin Small")
st.caption("Upload an image to detect wildfire vs no wildfire")

model = load_model()

file = st.file_uploader("Upload image", ["jpg", "png", "jpeg"])

if file:
    img = Image.open(file).convert("RGB")
    st.image(img, caption="Input Image", use_column_width=True)

    if st.button("Run Heatmap"):
        with st.spinner("Generating heatmap..."):
            overlay, label, prob = generate_custom_heatmap(model, img, val_transform, classes)
        st.subheader("Result")
        overlay_img = Image.fromarray((overlay * 255).astype(np.uint8))
        max_width = 800
        w_percent = (max_width / float(overlay_img.size[0]))
        h_size = int((float(overlay_img.size[1]) * float(w_percent)))
        overlay_img = overlay_img.resize((max_width, h_size), Image.LANCZOS)

        st.image(overlay_img, caption=f"Prediction: {label} | Probability: {prob:.6f}")

        st.write("Class:", label)
        st.write("Confidence:", f"{prob:.6f}")
