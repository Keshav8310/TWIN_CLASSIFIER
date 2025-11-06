import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import timm
import numpy as np
import os
from PIL import Image
import math



# ===============================
# ARCFACE IMPLEMENTATION
# ===============================
class ArcMarginProduct(nn.Module):
    def __init__(self, in_features, out_features, scale=30.0, margin=0.5):
        super(ArcMarginProduct, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.scale = scale
        self.margin = margin
        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, features, labels):
        # Normalize features and weights
        features = nn.functional.normalize(features, p=2, dim=1)
        weights = nn.functional.normalize(self.weight, p=2, dim=1)
        
        # Calculate cosine similarity
        cos_theta = nn.functional.linear(features, weights)
        cos_theta = torch.clamp(cos_theta, -1.0 + 1e-7, 1.0 - 1e-7)
        
        # Calculate theta
        theta = torch.acos(cos_theta)
        
        # Add angular margin
        target_logit = torch.cos(theta + self.margin)
        
        # Create one-hot encoding for labels
        one_hot = torch.zeros_like(cos_theta)
        one_hot.scatter_(1, labels.view(-1, 1), 1.0)
        
        # Apply margin only to target class
        output = torch.where(one_hot.bool(), target_logit, cos_theta)
        
        # Scale the output
        output *= self.scale
        
        return output

# ===============================
# HYBRID MODEL (Swin + InceptionV4 + ArcFace)
# ===============================
class HybridTwinNet(nn.Module):
    def __init__(self, num_classes):
        super(HybridTwinNet, self).__init__()
        # Swin Transformer
        self.swin = timm.create_model('swin_tiny_patch4_window7_224', pretrained=True, num_classes=0)
        # InceptionV4
        self.incep = timm.create_model('inception_v4', pretrained=True, num_classes=0)
        # Fully Connected Layer
        self.fc = nn.Linear(768 + 1536, 512)
        # Activation Function
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        # ArcFace
        self.arcface = ArcMarginProduct(512, num_classes, scale=30.0, margin=0.5)

    def forward(self, x, labels=None):
        swin_feat = self.swin(x)
        incep_feat = self.incep(x)
        fused = torch.cat((swin_feat, incep_feat), dim=1)
        fused = self.relu(self.fc(fused))
        fused = self.dropout(fused)
        fused = nn.functional.normalize(fused, p=2, dim=1)

        if self.training and labels is not None:
            logits = self.arcface(fused, labels)
            return logits, fused
        else:
            weights = nn.functional.normalize(self.arcface.weight, p=2, dim=1)
            logits = nn.functional.linear(fused, weights) * self.arcface.scale
            return logits, fused

# ===============================
# DEVICE SETUP
# ===============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===============================
# PREDICTION FUNCTION
# ===============================
def predict_image(img_path, model, class_names, threshold=0.15, cos_threshold=0.35):
    """
    Predict identity of a single image.
    
    Args:
        img_path: Path to the image file
        model: Trained model
        class_names: List of class names
        threshold: Softmax-confidence threshold for unknown detection
        cos_threshold: Cosine similarity threshold for unknown detection (on normalized features)
    
    Returns:
        Dictionary with predictions and confidences
    """
    # Load and preprocess image
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    try:
        image = Image.open(img_path).convert('RGB')
        image = transform(image).unsqueeze(0).to(device)
    except Exception as e:
        return {"error": f"Could not load image: {str(e)}"}
    
    # Get predictions
    model.eval()
    with torch.no_grad():
        logits, feats = model(image)
        # Softmax probabilities (scaled by ArcFace scale)
        probabilities = torch.softmax(logits, dim=1)
        max_prob, predicted_idx = torch.max(probabilities, dim=1)
        
        # Cosine similarity to class weights for open-set check
        if hasattr(model, 'arcface') and hasattr(model.arcface, 'weight'):
            weights = nn.functional.normalize(model.arcface.weight, p=2, dim=1)
            cosines = nn.functional.linear(feats, weights)  # in [-1, 1]
            max_cos, _ = torch.max(cosines, dim=1)
            max_cos_val = max_cos.item()
        else:
            max_cos_val = 1.0
        
        confidence = max_prob.item()
        predicted_class = class_names[predicted_idx.item()]
        
        # Unknown detection: be strict (require both softmax and cosine to be high)
        is_unknown = (confidence < threshold) or (max_cos_val < cos_threshold)
        
        if is_unknown:
            return {
                "predicted_class": "Unknown Twin",
                "confidence": 0.0,
                "all_probabilities": {}
            }
        
        # Otherwise, return sorted class probabilities
        all_probs = probabilities.squeeze().cpu().numpy()
        results = {}
        for i, (class_name, prob) in enumerate(zip(class_names, all_probs)):
            if prob >= 0.01:
                results[class_name] = prob * 100
        sorted_results = dict(sorted(results.items(), key=lambda x: x[1], reverse=True))
        
        return {
            "predicted_class": predicted_class,
            "confidence": confidence * 100,
            "all_probabilities": sorted_results
        }

def print_prediction_results(result):
    """
    Print prediction results in the requested format.
    
    Args:
        result: Dictionary returned by predict_image function
    """
    if "error" in result:
        print(f"Error: {result['error']}")
        return
    
    print(f"Predicted: {result['predicted_class']}")
    print(f"Confidence: {result['confidence']:.1f}%")
    print("\nAll twin probabilities:")
    
    if result['predicted_class'] == "Unknown Twin":
        print("  Unknown Twin → 100.0%")
        for twin_name, prob in result['all_probabilities'].items():
            print(f"  {twin_name} → {prob:.1f}%")
    else:
        for twin_name, prob in result['all_probabilities'].items():
            print(f"  {twin_name} → {prob:.1f}%")

# ===============================
# MAIN TESTING FUNCTION
# ===============================
def main():
    print("="*60)
    print("🧪 TWIN CLASSIFICATION - TESTING ONLY")
    print("="*60)
    
    # Check if trained model exists
    model_path = "best_model.pth"
    if not os.path.exists(model_path):
        print(f"❌ Trained model not found: {model_path}")
        print("Please run training first using: python iden.py")
        return
    
    try:
        # Load the trained model
        print(f"📁 Loading trained model from: {model_path}")
        checkpoint = torch.load(model_path, map_location=device)
        class_names = checkpoint['class_names']
        model = HybridTwinNet(len(class_names)).to(device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        print(f"✅ Model loaded successfully!")
        print(f"📊 Trained classes: {class_names}")
        print(f"🎯 Device: {device}")
        print(f"📈 Model was trained for {checkpoint.get('epoch', 'unknown')} epochs")
        val_loss = checkpoint.get('val_loss', 'unknown')
        if isinstance(val_loss, (int, float)):
            print(f"📉 Best validation loss: {val_loss:.4f}")
        else:
            print(f"📉 Best validation loss: {val_loss}")
        
        # Interactive testing loop
        print("\n" + "="*50)
        print("🎯 INTERACTIVE TESTING MODE")
        print("="*50)
        
        while True:
            print("\n" + "-"*30)
            img_path = input("Enter image path to test (or 'quit' to exit): ").strip()
            
            if img_path.lower() == 'quit':
                print("👋 Testing completed!")
                break
                
            if not img_path:
                print("⚠️  Please enter a valid image path")
                continue
                
            if not os.path.exists(img_path):
                print(f"❌ Image not found: {img_path}")
                continue
            
            print(f"\n🔍 Testing: {img_path}")
            result = predict_image(img_path, model, class_names)
            print_prediction_results(result)
            
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
