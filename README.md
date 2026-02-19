# 🫁 Pneumonia Detector

A deep learning-based web application that detects **Pneumonia from chest X-ray images** using a fine-tuned **ResNet-152** model served via ONNX Runtime and a **Flask** web interface.


## 🚀 Features

- 🔬 **AI-powered detection** using a ResNet-152 model trained on chest X-rays
- ⚡ **Fast inference** via ONNX Runtime (supports both CPU and CUDA)
- 🌐 **Flask web app** with a clean, responsive UI
- 📁 Supports `PNG`, `JPG`, `JPEG`, and `JFIF` image formats
- 🗑️ Uploaded images are automatically deleted after prediction (privacy-first)
- 📄 Informational pages: About & Symptoms

---

## 🛠️ Tech Stack

| Layer        | Technology                          |
|-------------|--------------------------------------|
| Model        | ResNet-152 (PyTorch → ONNX)         |
| Inference    | ONNX Runtime (CPU / CUDA)           |
| Backend      | Python, Flask                        |
| Frontend     | HTML, CSS, JavaScript (Jinja2)      |
| Image I/O    | OpenCV, Pillow                       |

---

## 📁 Project Structure

```
detector/
│
├── app.py                  # Flask application entry point
├── predict.py              # PneumoniaPredictor class (ONNX inference)
├── detect.py               # NightPredictor class (PyTorch inference)
├── onnx_convertor.py       # Script to convert PyTorch .pt → ONNX
│
├── model/
│   ├── resnet152.onnx      # ONNX model (used for inference)
│   └── resnet_new.pt       # Original PyTorch checkpoint
│
├── templates/
│   ├── base.html           # Base layout template
│   ├── index.html          # Main upload page
│   ├── symptoms.html       # Pneumonia symptoms page
│   └── about.html          # About page
│
├── static/                 # CSS, JS, and image assets
├── uploads/                # Temporary folder for uploaded images
├── Dataset/                # Training dataset (not tracked in git)
├── ResNet152.ipynb         # Model training notebook
└── requirements.txt        # Python dependencies
```

---

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/riazraja1122/pneumonia-detector.git
cd pneumonia-detector
```

### 2. Create and activate a virtual environment

```bash
python -m venv myenv
source myenv/bin/activate        # Linux / macOS
myenv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the model file

Place your ONNX model inside the `model/` directory:

```
model/resnet152.onnx
```

> **Note:** The model file is large (~222 MB) and is excluded from version control via `.gitignore`. Download it separately or train your own using `ResNet152.ipynb`.

### 5. Run the application

```bash
python app.py
```

Then open your browser and navigate to:

```
http://127.0.0.1:5000
```

---

## 📦 Requirements

Key dependencies:

- `flask`
- `onnxruntime` (or `onnxruntime-gpu` for CUDA)
- `opencv-python`
- `Pillow`
- `numpy`
- `torch` *(only needed for model conversion)*
- `torchvision` *(only needed for model conversion)*

---

## 🔄 Converting PyTorch Model to ONNX

If you have a `.pt` checkpoint and want to convert it to ONNX format:

```bash
python onnx_convertor.py
```

Update the file paths inside `onnx_convertor.py` to match your model location before running.

---

## 🧠 Model Details

| Property       | Value                          |
|---------------|-------------------------------|
| Architecture   | ResNet-152                    |
| Input Size     | 96 × 96 (ONNX) / 224 × 224 (PT) |
| Classes        | Normal (0), Pneumonia (1)     |
| Training Data  | Chest X-Ray Images (Kaggle)   |
| Export Format  | ONNX                          |

---

## 🌐 API Endpoints

| Route       | Method     | Description                        |
|------------|------------|------------------------------------|
| `/`         | GET, POST  | Main page — upload X-ray image    |
| `/symptoms` | GET        | Pneumonia symptoms information    |
| `/about`    | GET        | About the project                 |

**POST `/`** — Upload an image and receive a JSON response:

```json
{
  "is_pneumonia": true,
  "class_name": "Pneumonia"
}
```

---

## ⚠️ Disclaimer

> This tool is intended for **educational and research purposes only**. It is **not a substitute for professional medical advice, diagnosis, or treatment**. Always consult a qualified healthcare provider for medical decisions.

---

## 📜 License

This project is licensed under the [MIT License](LICENSE).

---

## 🙋‍♂️ Author

Made with ❤️ — feel free to open issues or submit pull requests!
