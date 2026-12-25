# Integrated Text-to-Image Generation System

This project integrates four image-generation models:

1. Stable Diffusion v1.5 with custom Flower LoRA
2. Original Conditional GAN
3. Improved Conditional GAN
4. Attention Conditional GAN

## Additional Components

- DistilBERT text preprocessing and embedding generation
- GAN model comparison
- Classifier-guided GAN candidate selection
- Oxford-IIIT Flowers-102 public dataset analysis

## Project Architecture

Text Prompt → Text Preprocessing → Embeddings → Image Generation

Stable Diffusion and GAN models are available through
the interactive Gradio interface.

## Dataset

Oxford-IIIT Flowers-102 is used for public dataset analysis.
