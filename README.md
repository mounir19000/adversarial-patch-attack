# Adversarial Patch Attack on Deep Neural Networks

A practical implementation of **universal adversarial patch attacks** targeting image classifiers. The patch is trained to fool a ResNet-50 model (pretrained on ImageNet) into predicting a chosen target class regardless of the underlying image content.

## Overview

Adversarial patches are small, printable perturbations that can be physically applied to objects in the real world to deceive deep learning models. Unlike pixel-level attacks (e.g., FGSM), patches are **location-independent** and designed to be robust under various conditions.

This project implements the attack using **Expectation over Transformation (EOT)** — the patch is optimized over real images with random placements, making it transferable across scenes.

## Method

- **Model**: ResNet-50 pretrained on ImageNet (25.6M parameters, frozen weights)
- **Attack type**: Universal adversarial patch (white-box, targeted)
- **Training strategy**: EOT — patch applied at random positions on real images during optimization
- **Optimizer**: Adam with a cross-entropy loss on the target class
- **Output**: A patch saved as both a PNG image and a NumPy array

## Files

| File | Description |
|------|-------------|
| `adversarial_patch.ipynb` | Main notebook — full pipeline from patch training to evaluation |
| `adversarial_patch.png` | Generated adversarial patch (image format) |
| `adversarial_patch.npy` | Generated adversarial patch (NumPy array) |
| `Presentation.mkv` | Video walkthrough of the attack demonstration |

## Requirements

- Python 3.8+
- PyTorch
- torchvision
- Pillow
- NumPy
- Matplotlib
- requests

Install dependencies:

```bash
pip install torch torchvision pillow numpy matplotlib requests
```

## Usage

Open and run `adversarial_patch.ipynb` in **Jupyter** or **Google Colab**.

The notebook is structured as follows:

1. **Configuration & Imports** — setup, GPU detection, reproducibility seed
2. **Model Loading** — ResNet-50 pretrained on ImageNet, set to eval mode
3. **ImageNet Labels** — download human-readable class names for 1000 categories
4. **Training Images** — download real images used during EOT optimization
5. **Patch Training** — iterative optimization of the patch via backpropagation
6. **Evaluation** — apply the trained patch to test images and inspect predictions
7. **Export** — save the patch as `.png` and `.npy`

## Results

The trained patch reliably causes ResNet-50 to predict the target class when applied to diverse images, demonstrating the strength of universal adversarial perturbations in real-world-like conditions.

## References

- Brown et al., [*Adversarial Patch*](https://arxiv.org/abs/1712.09665), 2017
- Athalye et al., [*Synthesizing Robust Adversarial Examples*](https://arxiv.org/abs/1707.07397) (EOT), 2018
