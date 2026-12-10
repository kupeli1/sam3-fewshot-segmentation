import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
from pycocotools.coco import COCO
import albumentations as A
from sklearn.model_selection import train_test_split
from transformers import AutoModel
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def calculate_iou(pred, target, num_classes=6):
    ious = []
    pred_classes = torch.argmax(pred, dim=1)
    for cls in range(1, num_classes):
        pred_inds = pred_classes == cls
        target_inds = target == cls
        intersection = (pred_inds[target_inds]).long().sum().item()
        union = pred_inds.long().sum().item() + target_inds.long().sum().item() - intersection
        if union > 0:
            ious.append(intersection / union)
    return np.mean(ious) if ious else 0.0

class SegmentationDataset(Dataset):
    def __init__(self, ann_file, img_dir, img_ids=None, transform=None):
        if isinstance(ann_file, COCO):
            self.coco = ann_file
        else:
            self.coco = COCO(ann_file)
        self.img_dir = img_dir
        self.img_ids = img_ids if img_ids is not None else self.coco.getImgIds()
        self.transform = transform
        
    def __len__(self):
        return len(self.img_ids)
    
    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        img_info = self.coco.loadImgs(img_id)[0]
        img_path = os.path.join(self.img_dir, img_info['file_name'])
        
        image = cv2.imread(img_path)
        if image is None:
            image = np.zeros((1008, 1008, 3), dtype=np.uint8)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)
        combined_mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
        
        if len(anns) > 0:
            for ann in anns:
                mask = self.coco.annToMask(ann)
                combined_mask[mask > 0] = ann['category_id']
                
        if self.transform:
            augmented = self.transform(image=image, mask=combined_mask)
            image = augmented['image']
            combined_mask = augmented['mask']
        else:
            image = cv2.resize(image, (1008, 1008))
            combined_mask = cv2.resize(combined_mask, (1008, 1008), interpolation=cv2.INTER_NEAREST)
            
        image_tensor = torch.tensor(image).permute(2, 0, 1).float() / 255.0
        mask_tensor = torch.tensor(combined_mask).long()
        return image_tensor, mask_tensor

def get_models(adapter_path=None):
    sam3_model = AutoModel.from_pretrained("facebook/sam3").to(device)
    for param in sam3_model.parameters():
        param.requires_grad = False
    sam3_model.eval()

    adapter = nn.Conv2d(in_channels=1024, out_channels=6, kernel_size=1).to(device)
    if adapter_path and os.path.exists(adapter_path):
        adapter.load_state_dict(torch.load(adapter_path, map_location=device))
    return sam3_model, adapter

def train_model(ann_file, img_dir, save_dir='./checkpoints', epochs=50, batch_size=2, lr=1e-4, resume_training=False, progress_callback=None):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        
    try:
        coco_data = COCO(ann_file)
        all_img_ids = coco_data.getImgIds()
    except Exception as e:
        return f"Dataset loading error: {str(e)}", None

    if len(all_img_ids) == 0:
        return "Error: No images found in the dataset.", None
        
    if len(all_img_ids) > 1:
        train_ids, test_ids = train_test_split(all_img_ids, test_size=0.2, random_state=42)
    else:
        train_ids, test_ids = all_img_ids, []

    train_transform = A.Compose([
        A.Resize(1008, 1008),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.RandomBrightnessContrast(p=0.2),
    ])

    test_transform = A.Compose([
        A.Resize(1008, 1008)
    ])

    train_dataset = SegmentationDataset(coco_data, img_dir, img_ids=train_ids, transform=train_transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True) 

    if len(test_ids) > 0:
        test_dataset = SegmentationDataset(coco_data, img_dir, img_ids=test_ids, transform=test_transform)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    else:
        test_loader = None

    adapter_path = os.path.join(save_dir, 'sam3_prototip_best.pth') if resume_training else None
    sam3_model, adapter = get_models(adapter_path=adapter_path)
    adapter.train()

    optimizer = AdamW(adapter.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    best_loss = float('inf')
    checkpoint_path = os.path.join(save_dir, 'sam3_prototip_best.pth')

    logs = []
    epoch_train_losses = []
    epoch_val_losses = []
    epoch_val_ious = []
    
    for epoch in range(int(epochs)):
        epoch_loss = 0.0
        
        for step, (images, masks) in enumerate(train_loader):
            images = images.to(device)
            masks = masks.to(device)
            
            optimizer.zero_grad()
            
            with torch.no_grad(): 
                out = sam3_model.detector_model.vision_encoder(images)
                image_embeddings = out.last_hidden_state if hasattr(out, 'last_hidden_state') else (out[0] if type(out) in [tuple, list] else out)
                    
            if image_embeddings.dim() == 4:
                image_embeddings = image_embeddings.squeeze(1)
            batch_size_current = image_embeddings.shape[0]
            embed_dim = image_embeddings.shape[-1]
            
            image_embeddings = image_embeddings.permute(0, 2, 1).view(batch_size_current, embed_dim, 72, 72)
            
            predictions = adapter(image_embeddings)
            predictions_upscaled = nn.functional.interpolate(predictions, size=(1008, 1008), mode="bilinear", align_corners=False)
            
            loss = loss_fn(predictions_upscaled, masks)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
            if progress_callback:
                progress_callback(epoch + 1, int(epochs), step + 1, len(train_loader), loss.item())
            
        avg_train_loss = epoch_loss / len(train_loader)
        epoch_train_losses.append(avg_train_loss)
        
        # Validation
        val_loss = 0.0
        val_iou = 0.0
        if test_loader is not None:
            adapter.eval()
            with torch.no_grad():
                for val_images, val_masks in test_loader:
                    val_images = val_images.to(device)
                    val_masks = val_masks.to(device)
                    
                    out = sam3_model.detector_model.vision_encoder(val_images)
                    image_embeddings = out.last_hidden_state if hasattr(out, 'last_hidden_state') else (out[0] if type(out) in [tuple, list] else out)
                    
                    if image_embeddings.dim() == 4:
                        image_embeddings = image_embeddings.squeeze(1)
                    batch_size_current = image_embeddings.shape[0]
                    embed_dim = image_embeddings.shape[-1]
                    
                    image_embeddings = image_embeddings.permute(0, 2, 1).view(batch_size_current, embed_dim, 72, 72)
                    
                    predictions = adapter(image_embeddings)
                    predictions_upscaled = nn.functional.interpolate(predictions, size=(1008, 1008), mode="bilinear", align_corners=False)
                    
                    v_loss = loss_fn(predictions_upscaled, val_masks)
                    val_loss += v_loss.item()
                    val_iou += calculate_iou(predictions_upscaled, val_masks)
            
            val_loss /= len(test_loader)
            val_iou /= len(test_loader)
            epoch_val_losses.append(val_loss)
            epoch_val_ious.append(val_iou)
            adapter.train()

        target_metric = val_loss if test_loader is not None else avg_train_loss
        
        log_msg = f"Epoch {epoch+1}/{int(epochs)} | Train Loss: {avg_train_loss:.4f}"
        if test_loader is not None:
            log_msg += f" | Val Loss: {val_loss:.4f} | Val mIoU: {val_iou*100:.2f}%"
            
        if target_metric < best_loss:
            best_loss = target_metric
            torch.save(adapter.state_dict(), checkpoint_path)
            log_msg += " -> [BEST CHECKPOINT SAVED]"
            
        logs.append(log_msg)
        print(log_msg)

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, int(epochs)+1), epoch_train_losses, label='Train Loss', color='blue')
    if test_loader is not None:
        plt.plot(range(1, int(epochs)+1), epoch_val_losses, label='Validation Loss', color='orange')
    plt.xlabel('Epoch')
    plt.ylabel('Cross-Entropy Loss')
    plt.title('Training & Validation Loss')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    
    if test_loader is not None:
        plt.subplot(1, 2, 2)
        plt.plot(range(1, int(epochs)+1), [iou * 100 for iou in epoch_val_ious], label='Validation mIoU', color='green')
        plt.xlabel('Epoch')
        plt.ylabel('mIoU (%)')
        plt.title('Segmentation Performance (mIoU)')
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.legend()
        
    plot_path = os.path.join(save_dir, 'training_plot.png')
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()

    final_msg = f"Training Completed Successfully!\nBest Adapter Checkpoint Saved: {checkpoint_path}\n"
    if test_loader is not None:
        final_msg += f"Final Validation mIoU: {epoch_val_ious[-1]*100:.2f}%\n"
    final_msg += "\nLast 5 Epoch Logs:\n" + "\n".join(logs[-5:])
    
    return final_msg, plot_path

def run_inference(image, sam3_model, adapter):
    if image is None:
        return None
    
    original_h, original_w = image.shape[:2]
    image_resized = cv2.resize(image, (1008, 1008))
    
    image_tensor = torch.tensor(image_resized).permute(2, 0, 1).float() / 255.0
    image_tensor = image_tensor.unsqueeze(0).to(device)
    
    with torch.no_grad():
        out = sam3_model.detector_model.vision_encoder(image_tensor)
        image_embeddings = out.last_hidden_state if hasattr(out, 'last_hidden_state') else (out[0] if type(out) in [tuple, list] else out)
        
        if image_embeddings.dim() == 4:
            image_embeddings = image_embeddings.squeeze(1)
            
        batch_size_current = image_embeddings.shape[0]
        embed_dim = image_embeddings.shape[-1]
        image_embeddings = image_embeddings.permute(0, 2, 1).view(batch_size_current, embed_dim, 72, 72)
        
        predictions = adapter(image_embeddings)
        predictions_upscaled = nn.functional.interpolate(predictions, size=(1008, 1008), mode="bilinear", align_corners=False)
        
        predicted_mask = torch.argmax(predictions_upscaled, dim=1).squeeze(0).cpu().numpy()
    
    colors = [
        [0, 0, 0], [255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0], [255, 0, 255]
    ]
    
    colored_mask = np.zeros((1008, 1008, 3), dtype=np.uint8)
    for class_id in range(6):
        if class_id == 0:
            continue
        colored_mask[predicted_mask == class_id] = colors[class_id]
        
    colored_mask = cv2.resize(colored_mask, (original_w, original_h), interpolation=cv2.INTER_NEAREST)
    
    alpha = 0.5
    mask_boolean = np.any(colored_mask != [0, 0, 0], axis=-1)
    blended = image.copy()
    blended[mask_boolean] = cv2.addWeighted(image[mask_boolean], 1 - alpha, colored_mask[mask_boolean], alpha, 0)
    
    return blended