import torch
import torchvision
import torch.nn as nn

# Load your custom trained PyTorch model
# For resnet model
model = torchvision.models.resnet152(pretrained=False)
model.fc =  nn.Linear(2048, 2)
model.load_state_dict(torch.load('veh_dir/resnet_new.pt', map_location=torch.device('cpu')))
model.eval()

## For efficent model
# model = torchvision.models.efficientnet_b7(pretrained=False)
# model.classifier = nn.Sequential(
#     nn.Dropout(p=0.2, inplace=True),
#     nn.Linear(2560, 2),
#     nn.Sigmoid()
# )
# model.load_state_dict(torch.load('farwa/efficientNet/efficinet_best.pt', map_location=torch.device('cpu')))
# model.eval()

# Create example input tensor (adjust according to your model's input requirements)
dummy_input = torch.randn(1, 3, 224, 224)  # Example input tensor

# Export the model to ONNX
torch.onnx.export(model, dummy_input, "veh_dir/veh_direction.onnx", verbose=True)
