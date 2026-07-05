# Forest Fire Detection CNN Model (PyTorch) 🌲🔥

A deep learning computer vision project implementing a custom Convolutional Neural Network (CNN) in **PyTorch** to detect active forest fires from aerial and landscape photography. The model is trained to distinguish between fire-risk environments ("FIRE") and safe landscapes ("Non-Fire") with high reliability.

---

## 🚀 Key Performance & Metrics
- **Validation Accuracy:** **97.27%** after 10 epochs.
- **Dataset:** ~50,000+ total images (45,000+ training images, 6,000+ validation images) from the Kaggle Forest Fire and Non-Fire dataset.
- **Model Architecture:** Custom sequential CNN optimized for fast binary classification.
- **Format Formats:** Compiles weights to standard PyTorch `.pth` format and exports to `.onnx` for browser deployment.

---

## 🧱 Model Architecture (`FireDetectionNet`)
The custom network consists of:
1. **Conv2D Layer 1:** 3 channels input $\to$ 16 channels output, kernel size 3, stride 1, padding 1.
2. **BatchNorm2d & ReLU Activation**
3. **MaxPool2d:** Kernel size 2, stride 2.
4. **Conv2D Layer 2:** 16 channels $\to$ 32 channels output, kernel size 3, stride 1, padding 1.
5. **BatchNorm2d & ReLU Activation**
6. **MaxPool2d:** Kernel size 2, stride 2.
7. **Conv2D Layer 3:** 32 channels $\to$ 64 channels output, kernel size 3, stride 1, padding 1.
8. **BatchNorm2d & ReLU & MaxPool2d**
9. **Fully Connected / Linear Layers:** Linear mappings reducing dimensions with ReLU activations, outputting raw logit scores for 2 classes (`FIRE` and `Non-Fire`).

---

## 🛠️ Project Structure
- `IDL_Term_Project.ipynb` — The primary Google Colab Jupyter Notebook containing data downloading, normalization, custom model declaration, PyTorch training loop, accuracy evaluations, and classification reports.
- `true_binary_fire_model.pth` — Saved weights of the trained PyTorch network.
- `forest_fire_model.onnx` — Exported model weights in ONNX format for client-side web browser execution.

---

## 💻 How to Use and Train

### Prerequisites
Install dependencies via pip:
```bash
pip install torch torchvision numpy opencv-python pillow matplotlib
```

### Exporting the PyTorch Model to ONNX
To run the model on a web application using ONNX Runtime (like in our portfolio), convert the PyTorch `.pth` weights to `.onnx` using the following Python script:

```python
import torch
import torch.onnx

# 1. Initialize the custom model structure
model = FireDetectionNet()

# 2. Load trained PyTorch parameters
model.load_state_dict(torch.load("true_binary_fire_model.pth", map_location=torch.device('cpu')))
model.eval()

# 3. Dummy input matching model input size (Batch, Channels, Height, Width)
dummy_input = torch.randn(1, 3, 224, 224)

# 4. Export model
torch.onnx.export(
    model, 
    dummy_input, 
    "forest_fire_model.onnx", 
    export_params=True, 
    opset_version=11, 
    do_constant_folding=True, 
    input_names=['input'], 
    output_names=['output']
)
print("Model successfully exported to forest_fire_model.onnx!")
```

### Running Inference (Local Testing)
Use the script below to classify a single image locally using the trained weights:

```python
import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np

# Load and prepare image
image_path = "sample_forest_image.jpg"
image = Image.open(image_path).convert('RGB')

# ImageNet normalization transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

input_tensor = transform(image).unsqueeze(0) # Add batch dimension

# Predict class
with torch.no_grad():
    outputs = model(input_tensor)
    _, predicted = torch.max(outputs, 1)
    
classes = ["FIRE", "Non-Fire"]
print(f"Predicted class: {classes[predicted.item()]}")
```

---

## 🎨 Web Integration Demo
This model is compiled to ONNX so it runs **100% client-side** inside HTML/JS web portfolios using ONNX Runtime Web. It preprocesses images locally via the canvas API, feeds them into the model session, and outputs prediction confidence scores in real-time.
