import os
import argparse
from trainer import train_model

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SAM 3 Adapter CLI Training Pipeline (Optimized for HPC / TRUBA)")
    parser.add_argument("--ann_file", type=str, default="./dataset/result.json", help="Path to COCO JSON annotation file")
    parser.add_argument("--img_dir", type=str, default="./dataset/images/", help="Directory containing training images")
    parser.add_argument("--save_dir", type=str, default="./checkpoints", help="Directory to save model checkpoints and plots")
    parser.add_argument("--epochs", type=int, default=50, help="Total number of training epochs")
    parser.add_argument("--batch_size", type=int, default=2, help="Training batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Optimizer learning rate")
    parser.add_argument("--resume", action="store_true", help="Resume training from existing checkpoint")
    
    args = parser.parse_args()
    
    print(f"Starting CLI Training Pipeline (Target: {args.epochs} Epochs)...")
    
    if not os.path.exists(args.ann_file) or not os.path.exists(args.img_dir):
        print("ERROR: Annotation file or image directory not found at the specified paths.")
        exit(1)
        
    result, plot_path = train_model(
        ann_file=args.ann_file, 
        img_dir=args.img_dir, 
        save_dir=args.save_dir, 
        epochs=args.epochs, 
        batch_size=args.batch_size, 
        lr=args.lr,
        resume_training=args.resume
    )
    print(result)
    if plot_path:
        print(f"Training curve saved to: {plot_path}")