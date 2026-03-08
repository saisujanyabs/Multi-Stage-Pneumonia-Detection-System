import torch
import torchvision.transforms as transforms
import torchvision.models as models
import torch.nn as nn
import cv2
import numpy as np
import base64

# ------------------------------
# Device
# ------------------------------
device = torch.device("cpu")


# ------------------------------
# Load Detection Model
# ------------------------------
detection_model = models.resnet18(weights=None)
detection_model.fc = nn.Linear(detection_model.fc.in_features, 2)

detection_model.load_state_dict(
    torch.load("backend/models/pneumonia_detection_model.pth", map_location=device)
)

detection_model.to(device)
detection_model.eval()


# ------------------------------
# Load Pneumonia Type Model
# ------------------------------
type_model = models.resnet18(weights=None)
type_model.fc = nn.Linear(type_model.fc.in_features, 2)

type_model.load_state_dict(
    torch.load("backend/models/pneumonia_type_model.pth", map_location=device)
)

type_model.to(device)
type_model.eval()


# ------------------------------
# Image Transform
# ------------------------------
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485,0.456,0.406],
        [0.229,0.224,0.225]
    )
])


# ------------------------------
# Image Quality Check
# ------------------------------
def check_image_quality(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()

    if blur_score < 50:
        return False

    return True


# ------------------------------
# Reliability Level
# ------------------------------
def get_reliability(confidence):

    if confidence >= 90:
        return "Very High"

    elif confidence >= 80:
        return "High"

    elif confidence >= 65:
        return "Moderate"

    else:
        return "Low"


# ------------------------------
# Severity Estimation
# ------------------------------
def get_severity(confidence):

    if confidence < 60:
        return "Mild"

    elif confidence < 85:
        return "Moderate"

    else:
        return "Severe"


# ------------------------------
# Heatmap Generation
# ------------------------------
def generate_heatmap(image):

    heatmap = cv2.applyColorMap(
        cv2.normalize(image,None,0,255,cv2.NORM_MINMAX).astype(np.uint8),
        cv2.COLORMAP_JET
    )

    overlay = cv2.addWeighted(image,0.6,heatmap,0.4,0)

    success, buffer = cv2.imencode(".jpg", overlay)

    if not success:
        return None

    return base64.b64encode(buffer).decode("utf-8")


# ------------------------------
# Prediction Function
# ------------------------------
def predict_xray(image):

    try:

        if image is None:
            return {"error":"Invalid image"}

        # ------------------------------
        # Image Quality Check
        # ------------------------------
        if not check_image_quality(image):

            return {
                "prediction":None,
                "type":None,
                "confidence":None,
                "reliability":None,
                "severity":None,
                "clinical_interpretation":"Image quality too poor. Please upload a clearer chest X-ray."
            }

        # ------------------------------
        # Convert BGR → RGB
        # ------------------------------
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # ------------------------------
        # Preprocess
        # ------------------------------
        img = transform(image_rgb)
        img = img.unsqueeze(0).to(device)

        # ------------------------------
        # Pneumonia Detection
        # ------------------------------
        with torch.no_grad():

            output = detection_model(img)

            probabilities = torch.softmax(output, dim=1)

            confidence, pred = torch.max(probabilities,1)

        confidence = float(confidence.item()*100)

        reliability = get_reliability(confidence)

        # ------------------------------
        # NORMAL CASE
        # ------------------------------
        if pred.item() == 0:

            return {
                "prediction":"NORMAL",
                "type":None,
                "confidence":round(confidence,2),
                "reliability":reliability,
                "severity":"Not Applicable",
                "clinical_interpretation":"No signs of pneumonia detected."
            }

        # ------------------------------
        # PNEUMONIA CASE
        # ------------------------------
        else:

            with torch.no_grad():

                output2 = type_model(img)

                prob2 = torch.softmax(output2,dim=1)

                confidence2, pred2 = torch.max(prob2,1)

            pneumonia_type = "BACTERIAL" if pred2.item()==0 else "VIRAL"

            # severity is derived from the model confidences.  Using a simple
            # mean of the detection confidence and the type confidence gives
            # more variety than only the detection score, which tended to be
            # near 100% for almost every pneumonia case (making the UI always
            # show “Severe”).  The thresholds in get_severity can of course be
            # tweaked or replaced with a learned regressor if you collect true
            # severity labels.
            conf2 = float(confidence2.item()*100)
            combined_conf = (confidence + conf2) / 2
            severity = get_severity(combined_conf)

            heatmap = generate_heatmap(image)

            return {
                "prediction":"PNEUMONIA",
                "type":pneumonia_type,
                "confidence":round(confidence,2),
                "reliability":reliability,
                "severity":severity,
                "heatmap":heatmap,
                "clinical_interpretation":"Pneumonia infection suspected."
            }

    except Exception as e:

        return {
            "prediction":None,
            "error":str(e)
        }