import os
import zipfile
import shutil
import gradio as gr
from trainer import train_model, run_inference, get_models

def handle_training(dataset_zip, epochs, batch_size, lr, resume_training, progress=gr.Progress()):
    if dataset_zip is not None:
        extract_dir = "./temp_dataset"
        if os.path.exists(extract_dir):
            shutil.rmtree(extract_dir)
        os.makedirs(extract_dir, exist_ok=True)
        
        with zipfile.ZipFile(dataset_zip.name, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
            
        json_path = None
        img_dir = None
        for root, dirs, files in os.walk(extract_dir):
            for file in files:
                if file.endswith(".json"):
                    json_path = os.path.join(root, file)
            if "images" in dirs:
                img_dir = os.path.join(root, "images")
                
        if not json_path or not img_dir:
            return "Error: Uploaded ZIP must contain a COCO .json annotation file and an 'images' folder.", None, None
    else:
        json_path = "./dataset/result.json"
        img_dir = "./dataset/images/"
        if not os.path.exists(json_path) or not os.path.exists(img_dir):
            return "Error: Default './dataset/result.json' or './dataset/images/' not found. Please upload a dataset ZIP or mount the volume.", None, None

    def ui_progress(current_epoch, total_epochs, current_step, total_steps, loss):
        percent = (current_epoch - 1) / total_epochs + (current_step / total_steps) * (1 / total_epochs)
        progress(percent, desc=f"Epoch {current_epoch}/{total_epochs} | Step {current_step}/{total_steps} | Loss: {loss:.4f}")

    progress(0.01, desc="Initializing SAM 3 backbone and starting adapter training...")

    result, plot_path = train_model(
        ann_file=json_path,
        img_dir=img_dir,
        save_dir="./checkpoints",
        epochs=epochs,
        batch_size=int(batch_size),
        lr=float(lr),
        resume_training=resume_training,
        progress_callback=ui_progress
    )
    return result, "./checkpoints/sam3_prototip_best.pth", plot_path

def handle_inference(image, custom_model_file=None):
    if image is None:
        return None
        
    adapter_path = './checkpoints/sam3_prototip_best.pth'
    if custom_model_file is not None:
        adapter_path = custom_model_file.name
        
    sam3_model, adapter = get_models(adapter_path=adapter_path)
    return run_inference(image, sam3_model, adapter)

with gr.Blocks(title="SAM 3 - Few-Shot Segmentation Platform", theme=gr.themes.Soft()) as iface:
    gr.Markdown("# SAM 3 Few-Shot Segmentation & Training Platform")
    gr.Markdown("Lightweight adapter fine-tuning and inference pipeline built on top of Meta's frozen **SAM 3** vision backbone.")
    
    with gr.Tabs():
        with gr.TabItem("1. Model Training"):
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Dataset & Hyperparameters")
                    dataset_input = gr.File(
                        label="Custom COCO Dataset (.zip) — Optional (Uses ./dataset if empty)",
                        file_types=[".zip"]
                    )
                    epochs_input = gr.Slider(minimum=1, maximum=500, value=50, step=1, label="Epochs")
                    batch_size_input = gr.Slider(minimum=1, maximum=16, value=2, step=1, label="Batch Size")
                    lr_input = gr.Textbox(value="0.0001", label="Learning Rate")
                    resume_input = gr.Checkbox(label="Resume from existing checkpoint", value=False)
                    
                    train_btn = gr.Button("Start Training", variant="primary")
                    
                with gr.Column():
                    train_output = gr.Textbox(label="Training Logs & Metrics", lines=8)
                    download_output = gr.File(label="Download Trained Adapter (.pth)")
                    plot_output = gr.Image(label="Training Curves (Loss & mIoU)")
            
            train_btn.click(
                fn=handle_training,
                inputs=[dataset_input, epochs_input, batch_size_input, lr_input, resume_input],
                outputs=[train_output, download_output, plot_output]
            )

        with gr.TabItem("2. Model Inference"):
            gr.Markdown("Upload an unseen test image to evaluate segmentation masks. Optionally load a custom `.pth` adapter checkpoint.")
            with gr.Row():
                with gr.Column():
                    test_img_input = gr.Image(label="Input Image")
                    custom_model_input = gr.File(label="Custom Adapter Weights (.pth) — Optional", file_types=[".pth"])
                    gr.Markdown("**Mask Color Legend:** Class 1: Red | Class 2: Green | Class 3: Blue | Class 4: Yellow | Class 5: Magenta")
                test_img_output = gr.Image(label="Predicted Segmentation Overlay")
                
            test_btn = gr.Button("Run Inference", variant="primary")
            test_btn.click(
                fn=handle_inference,
                inputs=[test_img_input, custom_model_input],
                outputs=test_img_output
            )

if __name__ == "__main__":
    iface.queue().launch(server_name="0.0.0.0", server_port=7861)