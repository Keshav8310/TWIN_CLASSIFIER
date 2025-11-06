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
import time
from torch.amp import autocast, GradScaler

# ===============================
# CONFIG
# ===============================
BATCH_SIZE = 32  # Increased batch size for faster training
NUM_EPOCHS = 50   # Increased epochs for proper learning
LR = 2e-4        # Slightly higher learning rate for faster convergence
PATIENCE = 999   # Disabled early stopping to run all 50 epochs
DATA_DIR = "C:/Users/Keshav/Desktop/Twin_faces"  # folder structure: dataset/twins_faces/class1, class2...

# Training log file
TRAINING_LOG_FILE = "training_epochs.log"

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
        features = nn.functional.normalize(features, p=2, dim=1)
        weights = nn.functional.normalize(self.weight, p=2, dim=1)
        cos_theta = nn.functional.linear(features, weights)
        cos_theta = torch.clamp(cos_theta, -1.0 + 1e-7, 1.0 - 1e-7)
        theta = torch.acos(cos_theta)
        target_logit = torch.cos(theta + self.margin)
        one_hot = torch.zeros_like(cos_theta)
        one_hot.scatter_(1, labels.view(-1, 1), 1.0)
        output = torch.where(one_hot.bool(), target_logit, cos_theta)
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
# DATASET & AUGMENTATION
# ===============================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# Validation transform (no augmentation)
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# ===============================
# DEVICE SETUP
# ===============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train_main():
    # ===============================
    # DATASET LOADING
    # ===============================
    dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
    num_classes = len(dataset.classes)
    class_names = dataset.classes
    
    # Initialize training log
    training_history = []
    print(f"📝 Training logs will be saved to: {TRAINING_LOG_FILE}")

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    val_dataset_full = datasets.ImageFolder(DATA_DIR, transform=val_transform)
    val_dataset_full.samples = [val_dataset_full.samples[i] for i in val_dataset.indices]
    val_dataset_full.targets = [val_dataset_full.targets[i] for i in val_dataset.indices]

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset_full, batch_size=BATCH_SIZE, shuffle=False)

    # ===============================
    # MODEL, OPTIMIZER, SCHEDULER, AMP
    # ===============================
    model = HybridTwinNet(num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    scaler = GradScaler(enabled=torch.cuda.is_available())

    checkpoint_path = "checkpoint.pth"
    best_model_path = "best_model.pth"

    # ===============================
    # RESUME FROM CHECKPOINT (if exists)
    # ===============================
    start_epoch = 0
    best_metric = -1.0
    if os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device)
        try:
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if "scheduler_state_dict" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if "scaler_state_dict" in ckpt and torch.cuda.is_available():
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            start_epoch = ckpt.get("epoch", 0) + 1
            best_metric = ckpt.get("best_metric", -1.0)
            print(f"Resuming training from epoch {start_epoch}/{NUM_EPOCHS} (best_metric={best_metric:.4f})")
            
            # If we're at the last epoch, we need to run it
            if start_epoch >= NUM_EPOCHS:
                print(f"Training already completed! All {NUM_EPOCHS} epochs finished.")
                print(f"Best model achieved: {best_metric:.4f}")
                return
        except Exception as e:
            print(f"Failed to fully load checkpoint, starting fresh. Reason: {e}")
    else:
        print("Starting training from scratch.")

    # ===============================
    # TRAINING LOOP (with AMP)
    # ===============================
    patience_counter = 0
    try:
        for epoch in range(start_epoch, NUM_EPOCHS):
            epoch_start_time = time.time()
            model.train()
            running_loss = 0.0
            all_preds, all_labels = [], []

            for imgs, labels in train_loader:
                imgs, labels = imgs.to(device), labels.to(device)

                optimizer.zero_grad(set_to_none=True)
                with autocast('cuda', enabled=torch.cuda.is_available()):
                    logits, _ = model(imgs, labels)
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                running_loss += loss.item()
                preds = torch.argmax(logits, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

            train_acc = accuracy_score(all_preds, all_labels)
            train_loss = running_loss / max(1, len(train_loader))

            # ---- Validation ----
            model.eval()
            val_running_loss = 0.0
            val_preds, val_labels_list = [], []
            with torch.no_grad():
                for imgs, labels in val_loader:
                    imgs, labels = imgs.to(device), labels.to(device)
                    logits, _ = model(imgs)
                    loss = criterion(logits, labels)
                    val_running_loss += loss.item()
                    preds = torch.argmax(logits, dim=1)
                    val_preds.extend(preds.cpu().numpy())
                    val_labels_list.extend(labels.cpu().numpy())

            val_loss = val_running_loss / max(1, len(val_loader))
            val_acc = accuracy_score(val_labels_list, val_preds)
            val_precision = precision_score(val_labels_list, val_preds, average="weighted", zero_division=0)
            val_recall = recall_score(val_labels_list, val_preds, average="weighted", zero_division=0)
            val_f1 = f1_score(val_labels_list, val_preds, average="weighted", zero_division=0)

            scheduler.step(val_loss)

            epoch_time = time.time() - epoch_start_time
            
            # Create epoch log entry
            epoch_log = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_precision": val_precision,
                "val_recall": val_recall,
                "val_f1": val_f1,
                "epoch_time": epoch_time,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            }
            training_history.append(epoch_log)
            
            # Print to console
            print(
                f"Epoch [{epoch+1}/{NUM_EPOCHS}] "
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, "
                f"Prec: {val_precision:.4f}, Recall: {val_recall:.4f}, F1: {val_f1:.4f} | "
                f"Time: {epoch_time:.1f}s"
            )
            
            # Save training history to file
            import json
            with open(TRAINING_LOG_FILE, 'w') as f:
                json.dump(training_history, f, indent=2)

            # Check for pause file
            if os.path.exists("pause_training.txt"):
                print("⏸️  Pause file detected. Training paused. Delete 'pause_training.txt' to resume.")
                # Save checkpoint before pausing
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "scaler_state_dict": scaler.state_dict() if torch.cuda.is_available() else None,
                        "best_metric": best_metric,
                        "class_names": class_names,
                    },
                    checkpoint_path,
                )
                print(f"💾 Checkpoint saved to {checkpoint_path} before pausing")
                break

            # Determine metric to track best model
            current_metric = val_f1 if not np.isnan(val_f1) else val_acc
            if current_metric > best_metric:
                best_metric = current_metric
                torch.save({"model_state_dict": model.state_dict(), "class_names": class_names}, best_model_path)
                print(f"✅ New best model saved to {best_model_path} (metric={best_metric:.4f})")
                patience_counter = 0
            else:
                patience_counter += 1

            # Save checkpoint every epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict() if torch.cuda.is_available() else None,
                    "best_metric": best_metric,
                    "class_names": class_names,
                },
                checkpoint_path,
            )
            print(f"💾 Checkpoint saved to {checkpoint_path} at epoch {epoch+1}")

            if patience_counter >= PATIENCE:
                print("Early stopping triggered")
                break

    except KeyboardInterrupt:
        print("\n⏸️  Training interrupted by user (Ctrl+C)")
        print("💾 Saving checkpoint before exiting...")
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict() if torch.cuda.is_available() else None,
                "best_metric": best_metric,
                "class_names": class_names,
            },
            checkpoint_path,
        )
        print(f"✅ Checkpoint saved to {checkpoint_path}")
        print("🔄 To resume training, simply run the script again: python iden.py")
        return

    # ===============================
    # CONFUSION MATRIX using best model
    # ===============================
    if os.path.exists(best_model_path):
        best = torch.load(best_model_path, map_location=device)
        model.load_state_dict(best["model_state_dict"])
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            logits, _ = model(imgs)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=300, bbox_inches='tight')
    plt.close()

# ===============================
# PREDICTION FUNCTION
# ===============================
def predict_image(img_path, model, class_names, threshold=0.15, cos_threshold=0.35):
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

    model.eval()
    with torch.no_grad():
        logits, feats = model(image)
        probabilities = torch.softmax(logits, dim=1)
        max_prob, predicted_idx = torch.max(probabilities, dim=1)
        if hasattr(model, 'arcface') and hasattr(model.arcface, 'weight'):
            weights = nn.functional.normalize(model.arcface.weight, p=2, dim=1)
            cosines = nn.functional.linear(feats, weights)
            max_cos, _ = torch.max(cosines, dim=1)
            max_cos_val = max_cos.item()
        else:
            max_cos_val = 1.0
        confidence = max_prob.item()
        predicted_class = class_names[predicted_idx.item()]
        is_unknown = (confidence < threshold) or (max_cos_val < cos_threshold)
        if is_unknown:
            return {"predicted_class": "Unknown Twin", "confidence": 0.0, "all_probabilities": {}}
        all_probs = probabilities.squeeze().cpu().numpy()
        results = {}
        for class_name, prob in zip(class_names, all_probs):
            if prob >= 0.01:
                results[class_name] = prob * 100
        sorted_results = dict(sorted(results.items(), key=lambda x: x[1], reverse=True))
        return {"predicted_class": predicted_class, "confidence": confidence * 100, "all_probabilities": sorted_results}

def print_prediction_results(result):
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
# MAIN EXECUTION
# ===============================
if __name__ == "__main__":
    train_main()
    print("Training completed!")
    print(f"Best model saved as 'best_model.pth'")
    print(f"Confusion matrix saved as 'confusion_matrix.png'")
    print("\nTo test images interactively, run: python test_only.py")