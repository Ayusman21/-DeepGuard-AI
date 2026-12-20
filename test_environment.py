
import torch
import torchvision
import cv2
import numpy as np

print("DeepGuard-AI Environment Check")
print("-" * 40)

print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("OpenCV:", cv2.__version__)
print("NumPy:", np.__version__)

print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("Running on CPU")

# Test tensor computation
x = torch.rand(3, 3)
print("\nTensor computation successful!")
print(x)

print("\nEnvironment ready!")
