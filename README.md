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
- `IDL_Term_Project.ipynb` — The primary Google Colab Jupyter Notebook containing data downloading, normalization, custom model declaration, PyTorch training loop, accuracy evaluations, 

---

## 🎨 Web Integration Demo
This model is compiled to ONNX so it runs **100% client-side** inside HTML/JS web portfolios using ONNX Runtime Web. It preprocesses images locally via the canvas API, feeds them into the model session, and outputs prediction confidence scores in real-time.
