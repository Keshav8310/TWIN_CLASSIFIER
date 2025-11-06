# Twin Classification with Swin Transformer + Inception v4 + ArcFace

This project implements a hybrid deep learning model for twin classification using Swin Transformer, Inception v4, and ArcFace loss.

## 🚀 Quick Start

### Step 1: Install Dependencies

Open Command Prompt or PowerShell and run:

```bash
# Install PyTorch (CPU version for Windows)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install other required packages
pip install timm scikit-learn matplotlib seaborn Pillow numpy
```

### Step 2: Prepare Your Dataset

Create the following directory structure:
```
C:/Users/Keshav/Desktop/Twin_faces/
├── twin_1/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── twin_2/
│   ├── image1.jpg
│   └── ...
└── twin_3/
    ├── image1.jpg
    └── ...
```

### Step 3: Check Dataset

```bash
python check_dataset.py
```

### Step 4: Run Training

```bash
python run_training.py
```

### Step 5: Test Predictions

```bash
python test_prediction.py
```

## 📁 Files

- `run_training.py` - Complete training script with all dependencies
- `check_dataset.py` - Script to verify dataset structure
- `test_prediction.py` - Script to test predictions
- `iden.py` - Original training script
- `run_training.bat` - Batch file for easy execution

## 🎯 Features

✅ **Hybrid Architecture**: Swin Transformer (768) + Inception v4 (1536) → 512-dim fusion  
✅ **ArcFace Loss**: Angular margin for better twin discrimination  
✅ **Feature Normalization**: L2 normalization before ArcFace head  
✅ **Unknown Detection**: <15% confidence threshold for untrained twins  
✅ **Automatic Training**: Downloads pretrained models automatically  
✅ **Early Stopping**: Prevents overfitting  
✅ **Confusion Matrix**: Visual evaluation of model performance  

## 📊 Expected Output

### Training Output:
```
=== Twin Classification Training ===
✅ PyTorch already installed
✅ All modules imported successfully!
✅ Dataset found: C:/Users/Keshav/Desktop/Twin_faces
Config: Batch=8, Epochs=5, LR=0.0001
Loading dataset...
✅ Dataset loaded: 3 classes - ['twin_1', 'twin_2', 'twin_3']
✅ Data loaders created: 10 train batches, 3 val batches
Creating model...
✅ Model created on cpu
Starting training...

Epoch [1/5]
  Batch 0/10, Loss: 2.3456
  Batch 5/10, Loss: 1.9876
  Train Loss: 2.1234, Train Acc: 0.4567
  Val Loss: 1.8765, Val Acc: 0.5678
  Prec: 0.5432, Recall: 0.5678, F1: 0.5555
  ✅ New best model saved!

🎉 Training completed!
Best model saved as 'best_twin_model.pth'
Confusion matrix saved as 'confusion_matrix.png'
```

### Prediction Output:
```
=== Twin Classification Prediction Test ===
📁 Loading trained model...
✅ Model loaded successfully!
📊 Trained classes: ['twin_1', 'twin_2', 'twin_3']
🎯 Device: cpu

🔍 Testing with Twin 2 images from: C:/Users/Keshav/Desktop/Twin_faces/twin_2
📸 Found 15 images to test

--- Test 1: twin2_image1.jpg ---
Predicted: twin_2
Confidence: 95.2%

All twin probabilities:
  twin_2 → 95.2%
  twin_1 → 3.1%
  twin_3 → 1.7%
✅ CORRECT PREDICTION!
```

## 🔧 Troubleshooting

### Issue: "No module named 'torch'"
**Solution:**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### Issue: "Dataset not found"
**Solution:** Ensure your dataset path is correct:
```python
DATA_DIR = "C:/Users/Keshav/Desktop/Twin_faces"
```

### Issue: "No images found"
**Solution:** Add image files (.jpg, .jpeg, .png, .bmp) to each twin folder

### Issue: "CUDA out of memory"
**Solution:** The script automatically uses CPU. For GPU, modify in `run_training.py`:
```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

## 🎉 Success Indicators

- ✅ Training completes without errors
- ✅ Model file `best_twin_model.pth` is created
- ✅ Confusion matrix `confusion_matrix.png` is generated
- ✅ Twin predictions show >90% confidence for trained images
- ✅ Unknown twins show <15% confidence

## 📞 Support

If you encounter any issues:
1. Run `python check_dataset.py` to verify dataset structure
2. Check that all dependencies are installed
3. Ensure sufficient disk space for model downloads
4. Verify image files are in supported formats (.jpg, .jpeg, .png, .bmp)
