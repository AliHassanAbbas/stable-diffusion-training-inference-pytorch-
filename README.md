# Stable Diffusion from Scratch with PyTorch

A compact, educational implementation of the main building blocks behind **latent diffusion image generation**. The notebook implements a VAE, a lightweight CLIP-style text encoder, a conditional U-Net, a DDPM noise scheduler, training loops, checkpoint utilities, and image-generation inference in PyTorch.

The project is designed as a hands-on architecture study, with tensor shapes and component-level code intended to make the diffusion pipeline easier to understand.

## Project pipeline

```text
Image
  │
  ▼
VAE Encoder ──► Latent representation
                    │
                    ▼
              Add timestep noise ◄──── DDPM scheduler
                    │
Text label           ▼
   │           Conditional U-Net ──► Predicted noise
   ▼                 │
Lightweight          ▼
CLIP-style       Reverse diffusion
text encoder         │
   │                 ▼
   └─► Cross-attention context
                     │
                     ▼
                Denoised latent
                     │
                     ▼
                VAE Decoder
                     │
                     ▼
               Generated image
```

## Components implemented

### 1. Attention modules
- Multi-head self-attention with query, key, and value projections
- Cross-attention to condition image denoising on text representations
- Attention operations implemented with PyTorch tensor operations

### 2. Variational autoencoder (VAE)
- Convolutional encoder and decoder
- Residual blocks and spatial attention
- Latent-space compression and reconstruction
- Reparameterized latent sampling
- Reconstruction loss and KL-divergence regularization

### 3. Lightweight CLIP-style text encoder
- Token and positional embeddings
- Transformer-style text layers and self-attention
- Text representations used as cross-attention context
- A deliberately reduced vocabulary, sequence length, and embedding dimension for a compact educational experiment

### 4. Conditional U-Net
- Residual convolutional blocks
- Downsampling and upsampling path
- Timestep embeddings
- Self-attention and text-conditioned cross-attention
- Noise-prediction output head

### 5. DDPM scheduler
- Forward diffusion / noise addition
- Cumulative alpha schedule
- Reverse denoising steps
- Configurable inference timesteps and image-to-image noise strength

### 6. Training, checkpoints, and inference
- VAE reconstruction and KL training objective
- Diffusion noise-prediction objective
- Gradient accumulation for memory-constrained training
- Saving and loading model state dictionaries
- Text-conditioned generation from Gaussian noise
- Image-to-image generation from a noised input image
- Classifier-free guidance support in the generation function
- VAE reconstruction checks and tensor-shape summaries

## Dataset and conditioning

The notebook uses **CIFAR-10**, resized to 64×64 and normalized to [-1, 1]. Its ten class labels (such as “cat”, “ship”, and “airplane”) provide simple class-conditioned text prompts.

The label-to-token conversion is a small deterministic educational encoding—not a general-purpose natural-language tokenizer. The notebook also defines a compact CLIP-style text encoder rather than loading the original pretrained CLIP text model.

## Run the notebook

Open **[Stable_Diffusion_From_Scratch.ipynb](https://github.com/AliHassanAbbas/stable-diffusion-training-inference-pytorch-/blob/main/Stable_Diffusion_From_Scratch.ipynb)** in Google Colab or Jupyter.

The notebook is configured with a small image size, compact model dimensions, batch size, and training schedule to make experimentation more manageable on limited GPU memory. Review the setup and configuration cells before running; training time and memory use depend on the available hardware.

## Technical expertise demonstrated

- PyTorch model implementation and custom neural-network modules
- Latent diffusion and denoising probabilistic models (DDPM)
- Variational autoencoders, latent representations, and KL regularization
- U-Net architecture, residual convolutional blocks, downsampling and upsampling
- Multi-head self-attention and cross-attention
- Transformer-style text encoding and text-conditioned image generation
- Sinusoidal timestep embeddings
- Noise schedules, forward diffusion, reverse sampling, and classifier-free guidance
- Image-to-image diffusion, checkpointing, training loops, and inference
- Dataset pipelines with torchvision, tensor-shape analysis, and GPU-aware experimentation

## Scope and limitations

This is a **small Stable-Diffusion-inspired educational implementation**, not a reproduction of the original Stable Diffusion model or its large-scale training run. The VAE, text encoder, and U-Net use reduced configurations; the text-conditioning path uses CIFAR-10 class labels and a compact custom token representation. It does not establish equivalence to pretrained Stable Diffusion, original CLIP, natural-language prompt quality, or production-scale image-generation performance.

The notebook contains a configuration comment referring to synthetic samples, while its dataset implementation constructs a CIFAR-10 dataset. The README describes the dataset implementation actually used by the data loader.

## Learning resource

The repository is part of a broader PyTorch education series. The accompanying playlist is available here:

[Stable Diffusion from Scratch with PyTorch — YouTube playlist](https://www.youtube.com/playlist?list=PLOW87P7MQGbE)

## Author

**Ali Hassan Abbas** — AI Researcher, PyTorch Specialist, and AI Educator.

- [GitHub](https://github.com/AliHassanAbbas)
- [LinkedIn](https://www.linkedin.com/in/alihassanofficial/)
- [YouTube](https://www.youtube.com/@mrelanofficial)
- [Portfolio](https://alihassanabbas.github.io)
