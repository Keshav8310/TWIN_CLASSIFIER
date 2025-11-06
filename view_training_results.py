#!/usr/bin/env python3
"""
View Training Results
This script displays training results in a formatted table and shows training progress.
"""

import json
import os
from datetime import datetime

def load_training_log(log_file="training_epochs.log"):
    """Load training log from file"""
    if not os.path.exists(log_file):
        print(f"❌ Training log file not found: {log_file}")
        return None
    
    try:
        with open(log_file, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"❌ Error reading training log: {e}")
        return None

def display_training_summary():
    """Display a summary of training progress"""
    print("=" * 80)
    print("🎯 TRAINING SUMMARY")
    print("=" * 80)
    
    # Check checkpoint info
    if os.path.exists("checkpoint.pth"):
        import torch
        try:
            checkpoint = torch.load("checkpoint.pth", map_location='cpu')
            epoch = checkpoint.get('epoch', 'Unknown')
            best_metric = checkpoint.get('best_metric', 'Unknown')
            print(f"📊 Last completed epoch: {epoch}")
            print(f"🏆 Best metric achieved: {best_metric:.4f}" if isinstance(best_metric, float) else f"🏆 Best metric achieved: {best_metric}")
        except:
            print("📊 Checkpoint exists but couldn't read details")
    
    # Check training log
    training_log = load_training_log()
    if training_log:
        print(f"📝 Training log contains {len(training_log)} epochs")
        if len(training_log) > 0:
            first_epoch = training_log[0]
            last_epoch = training_log[-1]
            print(f"📅 Training period: {first_epoch.get('timestamp', 'Unknown')} to {last_epoch.get('timestamp', 'Unknown')}")
    
    print()

def display_epoch_table(training_log, max_epochs=None):
    """Display epoch results in a table format"""
    if not training_log:
        return
    
    print("=" * 120)
    print("📈 EPOCH-BY-EPOCH RESULTS")
    print("=" * 120)
    
    # Table header
    print(f"{'Epoch':<6} {'Train Loss':<12} {'Train Acc':<12} {'Val Loss':<12} {'Val Acc':<12} {'Val F1':<12} {'Val Prec':<10} {'Val Rec':<10} {'Time(s)':<10} {'Timestamp':<20}")
    print("-" * 120)
    
    # Show all epochs or last N epochs based on max_epochs parameter
    if max_epochs is None:
        epochs_to_show = training_log  # Show all epochs
    else:
        epochs_to_show = training_log[-max_epochs:] if len(training_log) > max_epochs else training_log
    
    for epoch_data in epochs_to_show:
        epoch = epoch_data.get('epoch', 'N/A')
        train_loss = epoch_data.get('train_loss', 0)
        train_acc = epoch_data.get('train_acc', 0)
        val_loss = epoch_data.get('val_loss', 0)
        val_acc = epoch_data.get('val_acc', 0)
        val_f1 = epoch_data.get('val_f1', 0)
        val_prec = epoch_data.get('val_precision', 0)
        val_rec = epoch_data.get('val_recall', 0)
        epoch_time = epoch_data.get('epoch_time', 0)
        timestamp = epoch_data.get('timestamp', 'N/A')
        
        print(f"{epoch:<6} {train_loss:<12.4f} {train_acc:<12.4f} {val_loss:<12.4f} {val_acc:<12.4f} {val_f1:<12.4f} {val_prec:<10.4f} {val_rec:<10.4f} {epoch_time:<10.1f} {timestamp:<20}")
    
    if max_epochs is not None and len(training_log) > max_epochs:
        print(f"\n... showing last {max_epochs} epochs out of {len(training_log)} total epochs")
    else:
        print(f"\n... showing all {len(training_log)} epochs")
    
    print()

def display_best_epochs(training_log, top_n=5):
    """Display the best performing epochs"""
    if not training_log:
        return
    
    print("=" * 80)
    print("🏆 BEST PERFORMING EPOCHS")
    print("=" * 80)
    
    # Sort by validation F1 score (best first)
    sorted_epochs = sorted(training_log, key=lambda x: x.get('val_f1', 0), reverse=True)
    
    print(f"{'Rank':<6} {'Epoch':<8} {'Val F1':<12} {'Val Acc':<12} {'Train Acc':<12} {'Val Loss':<12}")
    print("-" * 80)
    
    for i, epoch_data in enumerate(sorted_epochs[:top_n]):
        rank = i + 1
        epoch = epoch_data.get('epoch', 'N/A')
        val_f1 = epoch_data.get('val_f1', 0)
        val_acc = epoch_data.get('val_acc', 0)
        train_acc = epoch_data.get('train_acc', 0)
        val_loss = epoch_data.get('val_loss', 0)
        
        print(f"{rank:<6} {epoch:<8} {val_f1:<12.4f} {val_acc:<12.4f} {train_acc:<12.4f} {val_loss:<12.4f}")
    
    print()

def display_training_progress(training_log):
    """Display training progress analysis"""
    if not training_log or len(training_log) < 2:
        return
    
    print("=" * 80)
    print("📊 TRAINING PROGRESS ANALYSIS")
    print("=" * 80)
    
    first_epoch = training_log[0]
    last_epoch = training_log[-1]
    
    # Calculate improvements
    train_loss_improvement = first_epoch.get('train_loss', 0) - last_epoch.get('train_loss', 0)
    train_acc_improvement = last_epoch.get('train_acc', 0) - first_epoch.get('train_acc', 0)
    val_loss_improvement = first_epoch.get('val_loss', 0) - last_epoch.get('val_loss', 0)
    val_acc_improvement = last_epoch.get('val_acc', 0) - first_epoch.get('val_acc', 0)
    
    print(f"📈 Training Loss: {first_epoch.get('train_loss', 0):.4f} → {last_epoch.get('train_loss', 0):.4f} (Δ: {train_loss_improvement:+.4f})")
    print(f"📈 Training Accuracy: {first_epoch.get('train_acc', 0):.4f} → {last_epoch.get('train_acc', 0):.4f} (Δ: {train_acc_improvement:+.4f})")
    print(f"📈 Validation Loss: {first_epoch.get('val_loss', 0):.4f} → {last_epoch.get('val_loss', 0):.4f} (Δ: {val_loss_improvement:+.4f})")
    print(f"📈 Validation Accuracy: {first_epoch.get('val_acc', 0):.4f} → {last_epoch.get('val_acc', 0):.4f} (Δ: {val_acc_improvement:+.4f})")
    
    # Check for overfitting
    final_train_acc = last_epoch.get('train_acc', 0)
    final_val_acc = last_epoch.get('val_acc', 0)
    acc_gap = final_train_acc - final_val_acc
    
    print(f"\n🔍 Overfitting Analysis:")
    if acc_gap > 0.1:
        print(f"   ⚠️  Potential overfitting detected (train-val gap: {acc_gap:.4f})")
    elif acc_gap > 0.05:
        print(f"   ⚠️  Slight overfitting possible (train-val gap: {acc_gap:.4f})")
    else:
        print(f"   ✅ Good generalization (train-val gap: {acc_gap:.4f})")
    
    print()

def main():
    print("🔍 Viewing Training Results...")
    print()
    
    # Display summary
    display_training_summary()
    
    # Load and display training log
    training_log = load_training_log()
    
    if training_log:
        # Display epoch table
        display_epoch_table(training_log)
        
        # Display best epochs
        display_best_epochs(training_log)
        
        # Display progress analysis
        display_training_progress(training_log)
    else:
        print("💡 No detailed training log found. Run training to generate epoch-by-epoch results.")
        print("   The training script has been updated to save detailed logs.")
    
    print("=" * 80)
    print("✅ Training results analysis complete!")
    print("\n📝 To resume training:")
    print("   python iden.py")
    print("\n📝 To view this information again:")
    print("   python view_training_results.py")

if __name__ == "__main__":
    main()
