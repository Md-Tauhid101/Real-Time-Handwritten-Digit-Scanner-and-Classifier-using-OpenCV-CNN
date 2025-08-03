import torch
import torch.nn as nn
import torchvision.transforms as transforms
import cv2 as cv


device = "cuda" if torch.cuda.is_available() else "cpu"

class TinyVGG_model(nn.Module):
  def __init__(self,
               input_shape: int,
               hidden_units: int,
               output_shape: int):
    super().__init__()
    self.conv_block_1 = nn.Sequential(
          nn.Conv2d(in_channels=input_shape,
                    out_channels=hidden_units,
                    kernel_size=3,
                    stride=1,
                    padding=1),
          nn.ReLU(),
          nn.Conv2d(in_channels=hidden_units,
                    out_channels=hidden_units,
                    kernel_size=3,
                    stride=1,
                    padding=1),
          nn.ReLU(),
          nn.MaxPool2d(kernel_size=2)
    )

    self.conv_block_2 = nn.Sequential(
        nn.Conv2d(in_channels=hidden_units,
                  out_channels=hidden_units,
                  kernel_size=3,
                  stride=1,
                  padding=1),
        nn.ReLU(),
        nn.Conv2d(in_channels=hidden_units,
                  out_channels=hidden_units,
                  kernel_size=3,
                  stride=1,
                  padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2)
    )

    self.classifier = nn.Sequential(
        nn.Flatten(),
        nn.Linear(in_features=hidden_units*7*7,
                  out_features=output_shape)
    )

  # Create forward method
  def forward(self, x):
    return self.classifier(self.conv_block_2(self.conv_block_1(x)))

# Create the instance of the TinyVGG model
handwritten_digit_model = TinyVGG_model(input_shape=1,
                               output_shape=10,
                               hidden_units=10)
handwritten_digit_model.to("cpu")

model_path = "Handwritten_digits.pth"
handwritten_digit_model.load_state_dict(torch.load(f = model_path, 
                                                   map_location=torch.device("cpu")))


# OpenCV
video_cap = cv.VideoCapture("video.mp4")
if not video_cap.isOpened():
    print("Error: Could not open video.")
    exit()

count = 0

# Read the video
while True:
    
    isFrame, img = video_cap.read()
    if not isFrame:
        print("Failed to read frame or video ended.")
        break
    
    # Convert the image into gray
    gray = cv.cvtColor(img,code=cv.COLOR_BGR2GRAY)
    
    # PreProcessing
    blurred = cv.GaussianBlur(gray, (5,5), 0)
    threshold = cv.adaptiveThreshold(blurred, 
                                     255, 
                                     cv.ADAPTIVE_THRESH_MEAN_C, 
                                     cv.THRESH_BINARY_INV, 
                                     11, 
                                     2)
    
    # find contours
    contours, _ = cv.findContours(image=threshold,
                                  mode=cv.RETR_EXTERNAL,
                                  method=cv.CHAIN_APPROX_SIMPLE)
    
    # Loop through contours and extract bounding boxes
    for cnt in contours:
        # Take the coordinates of the contours area
        x,y,w,h = cv.boundingRect(cnt)
        
        # Filter out small contours (or noise)
        if w > 10 and h>10:
            # Crop the digit region
            digit_region = threshold[y:y+h+10, x:x+w+10]
            
            # Resize the image into 28x28 for the model
            digit = cv.resize(digit_region, dsize=(28,28))
            
            # Draw rectangle around the digit
            cv.rectangle(img, (x,y), (x+w, y+h), (0,255,0), 2)
            # cv.imshow("Digit", img)
        
    if cv.waitKey(1) & 0xFF == ord("s"):
        # save the digit image
        cv.imwrite("digit%d.jpg" % count, digit)
        count+=1
        cv.waitKey(500)
        
    if cv.waitKey(1) & 0xFF == 27:
        break

video_cap.release()
cv.destroyAllWindows()

# Set the model to eval mode
with torch.inference_mode():
    # Normalize and reshape the image
    digit_tensor = torch.tensor(digit, dtype=torch.float32) / 255.0
    digit_tensor = digit_tensor.unsqueeze(0).unsqueeze(0) # double squeeze for batch size and color dimension
    
    # Sending the model to cpu
    digit_tensor = digit_tensor.to("cpu")
    
    # Predict
    output = handwritten_digit_model(digit_tensor)
    predicted_class = output.argmax(dim= 1).item()
    
    file = open("predicted_numbers.txt", "w+")
    file.write(str(predicted_class))
    file.close()
    
    print("Prediction: ", predicted_class)