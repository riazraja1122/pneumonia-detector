import numpy as np
from PIL import Image
import onnxruntime
import cv2

class PneumoniaPredictor:
    def __init__(self, model_onnx="model/resnet152.onnx"):
        self.model_onnx = model_onnx
        self.class_dict = {0: "Normal", 1: "Pneumonia"}  # Replace this with your class dictionary

        self.preprocess = self._preprocess_image

        # Initialize ONNX Runtime Inference Session
        self.ort_session = onnxruntime.InferenceSession(self.model_onnx,providers=["CUDAExecutionProvider", "CPUExecutionProvider"])

    def _preprocess_image(self, img):
        img = img.resize((96, 96))
        img_array = np.array(img, dtype=np.float32)
        img_array = img_array / 255.0  # Normalize to [0, 1]
        img_array = (img_array - np.array([0.1321, 0.1366, 0.1376])) / np.array([0.2580, 0.2590, 0.2617])
        img_array = np.transpose(img_array, (2, 0, 1))  # Change to channel-first format
        return np.expand_dims(img_array, axis=0).astype(np.float32)  # Ensure float32 data type

    def predict(self, cv_image):
        if cv_image is None:
            print("Error: Input image is None.")
            return None, None
        

        img = Image.fromarray(cv_image)

        # Preprocess the image
        batch = self.preprocess(img)

        # Run the ONNX model
        ort_inputs = {'input.1': batch}
        ort_outs = self.ort_session.run(None, ort_inputs)

        # Get prediction
        pred = np.argmax(ort_outs[0], axis=1)[0]

        prob = ort_outs[0][0][pred]

        cls_name = self.class_dict[pred]
        isPneumonia = True if pred == 0 else False
        return isPneumonia, cls_name

# Example usage
if __name__ == "__main__":
    cv_image = cv2.imread("test/3.jpg")
    predictor = PneumoniaPredictor()
    is_pneumonia, class_name = predictor.predict(cv_image)
    print(f"Is Pneumonia: {is_pneumonia}, Class: {class_name}")
