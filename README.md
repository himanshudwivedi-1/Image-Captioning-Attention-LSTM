# Advanced Image Captioning with Attention Mechanism

**Author:** Himanshu Dwivedi  
**Repository:** Image Captioning using CNN Encoder + LSTM Decoder with Attention

## Overview

This project implements a state-of-the-art image captioning system using:
- **CNN Encoder** (ResNet-101 or VGG16) to extract image features
- **LSTM Decoder** with Attention Mechanism to generate captions
- Trained on **Flickr8K & MSCOCO datasets**

## Key Features

✨ **CNN-LSTM Architecture** - Powerful image-to-text generation  
🎯 **Attention Mechanism** - Focus on relevant image regions while generating captions  
📊 **High Performance** - BLEU score optimization (BLEU-4: 33.29)  
🚀 **Easy to Deploy** - Pre-trained weights & inference scripts  
📈 **Beam Search Decoding** - Generates best possible captions  

## Technologies Used

- **PyTorch** - Deep learning framework
- **TorchVision** - Pre-trained CNN models (ResNet-101)
- **NLTK** - Natural language processing & BLEU scoring
- **Python 3.6+**
- **OpenCV, Pillow** - Image processing

## Project Structure

```
.
├── models/              # Model architectures (Encoder, Decoder, Attention)
├── datasets.py          # PyTorch Dataset classes
├── utils.py             # Helper utilities & data processing
├── train.py             # Training script
├── eval.py              # Evaluation & BLEU scoring
├── caption.py           # Image captioning inference
├── create_input_files.py # Data preprocessing
└── README.md            # This file
```

## Installation

```bash
# Clone the repository
git clone https://github.com/himanshudwivedi-1/Image-Captioning-Attention-LSTM.git
cd Image-Captioning-Attention-LSTM

# Install dependencies
pip install torch torchvision
pip install nltk pillow numpy matplotlib
pip install h5py
```

## Dataset

### Supported Datasets:
1. **Flickr8K** - 8,000 images with 5 captions each
2. **MSCOCO 2014** - 123,000 training images with 5 captions each

Download and prepare data using:
```bash
python create_input_files.py
```

## Usage

### Training

```bash
# Train from scratch
python train.py

# Resume from checkpoint
python train.py --checkpoint='models/checkpoint_coco_best.pth.tar'
```

**Training Parameters:**
- Batch size: 32
- Learning rate: 1e-4 (with Adam optimizer)
- Epochs: 20 (without fine-tuning) + 20 (with fine-tuning)
- Early stopping: Based on BLEU-4 score

### Inference

```bash
python caption.py --img='path/to/image.jpg' \
                  --model='models/BEST_checkpoint.pth.tar' \
                  --word_map='models/WORDMAP.json' \
                  --beam_size=5
```

### Generate Caption for Single Image

```python
from caption import caption_image_beam_search

image_path = 'path/to/image.jpg'
model_path = 'models/BEST_checkpoint.pth.tar'
word_map_path = 'models/WORDMAP.json'

caption = caption_image_beam_search(image_path, model_path, word_map_path, beam_size=5)
print("Generated Caption:", caption)
```

## Model Architecture

```
INPUT IMAGE (256x256x3)
    ↓
ENCODER (ResNet-101 - pretrained on ImageNet)
    ↓
ENCODED FEATURES (14x14x2048)
    ↓
ATTENTION MECHANISM
    ↓
LSTM DECODER (with attention-weighted features)
    ↓
CAPTION (sequence of words)
```

### Encoder
- ResNet-101 pretrained on ImageNet
- Remove final two layers (avgpool + fc)
- Output: 14×14 spatial features with 2048 channels

### Attention
- Computes attention weights over spatial locations
- Generates weighted average of encoder features
- Focuses on relevant regions for each word

### Decoder
- LSTM with 512 hidden units
- Embedding dimension: 512
- Learns to generate next word given:
  - Previous hidden state
  - Attention-weighted image encoding
  - Embedded previous word

## Performance Results

| Metric | Score |
|--------|-------|
| **BLEU-1** | 0.7311 |
| **BLEU-2** | 0.5674 |
| **BLEU-3** | 0.4011 |
| **BLEU-4** | 0.3329 |
| **Training Time** | 55 min/epoch (no fine-tune), 2.5 hr/epoch (fine-tune) |
| **Hardware** | Titan X (Pascal) GPU |

## Example Outputs

The model can generate captions like:
- "A man is holding a football"
- "Two people are playing frisbee in a park"
- "A cat is sitting on a table"

See `img/` folder for visualization examples with attention maps.

## Key Implementation Details

- **Teacher Forcing** during training for stable learning
- **Beam Search (k=5)** during inference for better captions
- **Doubly Stochastic Regularization** to encourage attending all pixels
- **Dynamic Batching** to handle variable caption lengths efficiently
- **Fine-tuning Strategy** - Train decoder first, then fine-tune encoder

## Future Improvements

- [ ] Implement Transformer-based architecture
- [ ] Add reinforcement learning training
- [ ] Support more datasets (Visual Genome, etc.)
- [ ] Deploy as REST API
- [ ] Multi-language support

## References

1. **Show, Attend and Tell: Neural Image Caption Generation with Visual Attention** (Xu et al., 2015)
   - https://arxiv.org/abs/1502.03044

2. **Bottom-Up and Top-Down Attention for Image Captioning** (Anderson et al., 2018)
   - https://arxiv.org/abs/1707.07998

3. **BLEU: a Method for Automatic Evaluation of Machine Translation** (Papineni et al., 2002)
   - http://www.aclweb.org/anthology/P02-1040.pdf

## License

MIT License - Open for research and educational use

## Contact & Social

**Author:** Himanshu Dwivedi  
**GitHub:** https://github.com/himanshudwivedi-1  
**Email:** Contact via GitHub profile

---

*Repository created: June 2026*
*Last Updated: 2026-06-28*
