Vision Transformer (ViT) for CIFAR-10 Classification
📖 Overview

This project implements a Vision Transformer (ViT) model from scratch using PyTorch to classify images from the CIFAR-10 dataset. The implementation includes advanced training techniques like mixed precision training, learning rate scheduling with warmup, and extensive data augmentation to achieve state-of-the-art performance on CIFAR-10.
🚀 Features

    Complete ViT Implementation: Custom Patch Embedding, Transformer Blocks, and Vision Transformer

    Advanced Training Techniques:

        Mixed Precision Training (FP16)

        Cosine Annealing with Warmup

        Label Smoothing

        Gradient Clipping

        AdamW Optimizer

    Data Augmentation:

        Random Cropping & Flipping

        Color Jitter

        Random Rotation

        Random Erasing

    Comprehensive Evaluation: Per-class accuracy and prediction visualization

    Model Checkpointing: Automatic saving of best performing model

📊 Model Architecture
text

Vision Transformer (ViT) Configuration:
- Input Size: 32x32 (CIFAR-10)
- Patch Size: 4x4
- Embedding Dimension: 384
- Transformer Depth: 12 layers
- Attention Heads: 8
- MLP Ratio: 4.0
- Dropout: 0.1

Total Parameters: ~15-20 million
🛠️ Installation
Prerequisites
bash

# Install required packages
pip install torch torchvision matplotlib numpy

For GPU Acceleration (Recommended)
bash

# For CUDA support (if available)
pip install torch torchvision --extra-index-url https://download.pytorch.org/whl/cu113

🎯 Usage
Training the Model

    Run the complete training script:

python

# The script will automatically:
# - Download CIFAR-10 dataset
# - Initialize the ViT model
# - Train for 150 epochs with all optimizations
# - Save the best model checkpoint
# - Generate training plots

python train_vit.py

    Or run in Google Colab:

        Upload the script to Google Colab

        Ensure GPU runtime (Runtime → Change runtime type → GPU)

        Run all cells

Testing the Model

The training script automatically includes testing, but you can also test separately:
python

from testing_utils import test_model, visualize_predictions

# Load and test the trained model
accuracy = test_model(model, test_loader, classes)
visualize_predictions(model, test_loader, classes)

📈 Performance
Expected Results
Metric	Value
Training Time	~2-3 hours (on GPU)
Best Accuracy	90-92%
Final Accuracy	89-91%
Training Progress

The script generates two plots:

    Training Loss: Shows loss convergence over epochs

    Test Accuracy: Tracks accuracy improvement during training

📁 Project Structure
text

vit-cifar10/
│
├── train_vit.py                 # Main training script
├── best_vit_model.pth          # Saved model checkpoint (after training)
├── training_results.png         # Training loss and accuracy plots
├── predictions.png             # Sample predictions visualization
│
├── model_components/
│   ├── patch_embedding.py      # Patch embedding implementation
│   ├── transformer_block.py    # Transformer encoder block
│   └── vision_transformer.py   # Complete ViT model
│
└── utils/
    ├── data_loader.py          # Data loading and augmentation
    ├── training_utils.py       # Training functions and schedulers
    └── testing_utils.py        # Evaluation and visualization

🔧 Key Components
1. Patch Embedding

    Converts 32x32 images into 4x4 patches

    Projects patches to 384-dimensional embeddings

    Adds positional encodings and CLS token

2. Transformer Blocks

    Multi-head self-attention mechanism

    Layer normalization and residual connections

    MLP with GELU activation and dropout

3. Training Optimizations

    Mixed Precision: Faster training with FP16

    Warmup Scheduler: Gradual learning rate increase

    Cosine Annealing: Smooth learning rate decay

    Label Smoothing: Better generalization

    Gradient Clipping: Training stability

🎮 Customization
Modify Model Architecture
python

model = VisionTransformer(
    img_size=32,
    patch_size=4,           # Try 2 for more patches
    embed_dim=256,          # Adjust embedding size
    depth=6,               # Number of transformer blocks
    num_heads=8,           # Attention heads
    mlp_ratio=4.0,
    dropout=0.1
)

Adjust Training Parameters
python

# In train_model_optimized function:
optimizer = optim.AdamW(model.parameters(), 
                       lr=0.001,           # Learning rate
                       weight_decay=0.05,  # Weight decay
                       betas=(0.9, 0.999))

criterion = nn.CrossEntropyLoss(label_smoothing=0.1)  # Label smoothing

📊 Results Interpretation
Training Logs
text

Epoch 1/150, Loss: 2.1543, Test Acc: 25.43%, LR: 0.000200
Epoch 50/150, Loss: 0.5432, Test Acc: 78.65%, LR: 0.000876
Epoch 100/150, Loss: 0.2341, Test Acc: 88.92%, LR: 0.000345
Epoch 150/150, Loss: 0.1234, Test Acc: 91.23%, LR: 0.000001

Best Test Accuracy: 91.45%

Output Files

    best_vit_model.pth: Best model weights

    training_results.png: Training curves

    predictions.png: Sample predictions with labels

🚀 Performance Tips

    Use GPU: Training is 10x faster on GPU

    Batch Size: 128 works well, adjust based on GPU memory

    Mixed Precision: Essential for faster training and larger models

    Data Augmentation: Crucial for preventing overfitting

    Learning Rate Scheduling: Warmup + Cosine Annealing works best

🔍 Troubleshooting
Common Issues

    Out of Memory Error

        Reduce batch size

        Use gradient accumulation

        Enable mixed precision

    Slow Training

        Enable GPU acceleration

        Use mixed precision training

        Increase batch size if possible

    Poor Accuracy

        Increase model depth/width

        Add more data augmentation

        Train for more epochs

        Adjust learning rate

📚 References

    An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale

    PyTorch Vision Transformer Implementation

    CIFAR-10 Dataset



## For Dino

# Text-Driven Image Segmentation with SAM 2

This project demonstrates text-prompted image segmentation using SAM 2 (Segment Anything Model 2) and GroundingDINO.

## Pipeline Description

### 1. Architecture Overview

The pipeline consists of three main components:

1. **Text-to-Box Conversion (GroundingDINO)**
   - Takes text prompts and converts them to bounding boxes
   - Uses zero-shot object detection capabilities
   - Outputs: Bounding boxes, labels, and confidence scores

2. **Box-to-Mask Conversion (SAM 2)**
   - Takes bounding boxes as region proposals
   - Generates precise segmentation masks
   - Uses the SAM 2 image predictor

3. **Visualization & Post-processing**
   - Overlays masks on original images
   - Displays bounding boxes and labels
   - Provides confidence scores

### 2. Workflow Steps

1. **Input**: Image + Text prompt
2. **Text Grounding**: GroundingDINO detects objects mentioned in text
3. **Region Proposals**: Bounding boxes from detection serve as region seeds
4. **Segmentation**: SAM 2 generates precise masks for each region
5. **Output**: Mask overlays with labels and confidence scores

### 3. Key Features

- **End-to-end pipeline**: From text to segmentation masks
- **Multiple object support**: Can detect and segment multiple objects in one pass
- **Configurable thresholds**: Adjustable detection and text matching thresholds
- **Video extension**: Support for video object segmentation (bonus feature)

## Installation & Setup

The notebook includes automatic installation cells that:
- Install required dependencies (torch, opencv, supervision, etc.)
- Download SAM 2 and GroundingDINO checkpoints
- Set up the complete environment

## Usage Examples

### Image Segmentation
```python
masks = text_driven_segmentation(
    image_path="image.jpg",
    text_prompt="person car dog",
    box_threshold=0.3,
    text_threshold=0.25
)