#!/usr/bin/env python3
"""
Extract Training History from Checkpoint
This script reads the checkpoint file and displays information about previous training runs.
"""

import torch
import os
import json
from datetime import datetime

def extract_checkpoint_info(checkpoint_path="checkpoint.pth"):
    """Extract information from checkpoint file"""
    if not os.path.exists(checkpoint_path):
        print(f"❌ Checkpoint file not found: {checkpoint_path}")
        return None
    
    try:
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        print("=== Training History from Checkpoint ===")
        print(f"📁 Checkpoint file: {checkpoint_path}")
        print(f"📊 File size: {os.path.getsize(checkpoint_path) / (1024*1024):.1f} MB")
        
        # Extract basic information
        epoch = checkpoint.get('epoch', 'Unknown')
        best_metric = checkpoint.get('best_metric', 'Unknown')
        class_names = checkpoint.get('class_names', [])
        
        print(f"\n📈 Training Progress:")
        print(f"   • Last completed epoch: {epoch}")
        print(f"   • Best metric achieved: {best_metric:.4f}" if isinstance(best_metric, float) else f"   • Best metric achieved: {best_metric}")
        print(f"   • Number of classes: {len(class_names)}")
        
        if class_names:
            print(f"   • Classes: {', '.join(class_names)}")
        
        # Check if optimizer state exists
        if 'optimizer_state_dict' in checkpoint:
            print(f"\n⚙️  Optimizer state: Available")
        
        # Check if scheduler state exists
        if 'scheduler_state_dict' in checkpoint:
            print(f"📉 Scheduler state: Available")
        
        # Check if scaler state exists
        if 'scaler_state_dict' in checkpoint:
            print(f"🎯 AMP Scaler state: Available")
        
        return checkpoint
        
    except Exception as e:
        print(f"❌ Error reading checkpoint: {e}")
        return None

def check_best_model(best_model_path="best_model.pth"):
    """Check information about the best model"""
    if not os.path.exists(best_model_path):
        print(f"❌ Best model file not found: {best_model_path}")
        return None
    
    try:
        best_model = torch.load(best_model_path, map_location='cpu')
        
        print(f"\n🏆 Best Model Information:")
        print(f"   📁 File: {best_model_path}")
        print(f"   📊 Size: {os.path.getsize(best_model_path) / (1024*1024):.1f} MB")
        
        if 'class_names' in best_model:
            print(f"   🏷️  Classes: {', '.join(best_model['class_names'])}")
        
        return best_model
        
    except Exception as e:
        print(f"❌ Error reading best model: {e}")
        return None

def create_training_log(checkpoint_path="checkpoint.pth", log_file="training_history.json"):
    """Create a JSON log file with training history"""
    checkpoint = extract_checkpoint_info(checkpoint_path)
    if not checkpoint:
        return
    
    # Create training history log
    history = {
        "timestamp": datetime.now().isoformat(),
        "checkpoint_info": {
            "epoch": checkpoint.get('epoch', 'Unknown'),
            "best_metric": checkpoint.get('best_metric', 'Unknown'),
            "class_names": checkpoint.get('class_names', []),
            "file_size_mb": os.path.getsize(checkpoint_path) / (1024*1024)
        },
        "model_files": {
            "checkpoint": checkpoint_path,
            "best_model": "best_model.pth" if os.path.exists("best_model.pth") else None,
            "confusion_matrix": "confusion_matrix.png" if os.path.exists("confusion_matrix.png") else None
        }
    }
    
    # Save to JSON file
    with open(log_file, 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"\n💾 Training history saved to: {log_file}")

def main():
    print("🔍 Extracting Training History...")
    print("=" * 50)
    
    # Extract checkpoint information
    checkpoint = extract_checkpoint_info()
    
    # Check best model
    best_model = check_best_model()
    
    # Create training log
    create_training_log()
    
    print("\n" + "=" * 50)
    print("✅ Training history extraction complete!")
    print("\n📝 To resume training from where you left off:")
    print("   python iden.py")
    print("\n📝 To view this information again:")
    print("   python extract_training_history.py")

if __name__ == "__main__":
    main()

