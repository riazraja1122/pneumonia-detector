import torch
import torchvision
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
import os
import cv2

class NightPredictor:
    def __init__(self, model_checkpoint="model/resnet_new.pt"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.checkpoint_path = model_checkpoint

        if os.path.exists(self.checkpoint_path) and self.checkpoint_path.endswith('.pt'):
            self.model_transfer = torchvision.models.resnet152(pretrained=False)
            self.model_transfer.fc =  nn.Linear(2048, 2)
            self.model_transfer.load_state_dict(torch.load(self.checkpoint_path, map_location=self.device))
            self.model_transfer.eval()

        self.class_dict = {0: "Enter", 1: "Exit"}  # Replace this with your class dictionary

        self.preprocess = T.Compose([
            T.Resize(size=256),
            T.ToTensor(),
            T.Normalize([0.5219, 0.5220, 0.5223], [0.2476, 0.2476, 0.2477])
        ])

    def predict_night(self, cv_image):
        img = Image.fromarray(cv_image)

        # Convert image to torch tensor and add batch dim
        batch = self.preprocess(img)
        batch = torch.unsqueeze(batch, 0)  # Adding batch dimension

        # We don't need gradients for test, so wrap in
        # no_grad to save memory
        with torch.no_grad():
            # Forward propagation
            output = self.model_transfer(batch)
            print(output)
            # Get prediction
            pred = torch.argmax(output, 1)

        prob = F.softmax(output, dim=1).tolist()[0]
        print(prob)
        cls_name = self.class_dict[pred.item()]

        return cls_name

# Example usage:
if __name__ == "__main__":
    # Assuming you have cv_image as your input image in OpenCV format
    cv_image = cv2.imread("./aa/car_0.jpg")  # Replace this with your actual cv_image
    night_predictor = NightPredictor()
    result = night_predictor.predict_night(cv_image)
    print("Prediction:", result)

 