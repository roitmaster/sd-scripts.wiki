NovelAI's proposed training method includes automatic captioning, tagging, and fine-tuning adapted for environments such as Windows + 12GB VRAM (for SD v1.x). Fine-tuning here refers to training a model using images and captions (excluding LoRA, Textual Inversion, or Hypernetworks).

Refer to the [common documentation on training](./train_README-ja.md) for additional details.

# Overview

This repository enables fine-tuning the U-Net of Stable Diffusion using Diffusers. It incorporates the following improvements inspired by NovelAI articles (the Aspect Ratio Bucketing implementation is original but based on NovelAI code):

* Uses the output from the second-to-last layer of CLIP (Text Encoder) instead of the last layer.
* Supports training at non-square resolutions (Aspect Ratio Bucketing).
* Extends token length from 75 to 225.
* Provides automatic captioning with BLIP and tagging with DeepDanbooru or WD14Tagger.
* Supports Hypernetwork training.
* Compatible with Stable Diffusion v2.0 (both base and 768/v).
* Reduces memory usage and accelerates training by precomputing and saving VAE outputs to disk.

By default, Text Encoder training is not performed. Commonly, U-Net alone is fine-tuned during model training, as seen in NovelAI. You can optionally enable Text Encoder training.

# Additional Features

## Modifications to CLIP Output

CLIP (Text Encoder) converts text into feature representations to guide image generation. Stable Diffusion uses the last layer's output, but this script allows using the second-to-last layer's output for improved prompt accuracy per NovelAI's findings. The original behavior of using the last layer's output is still supported.

> **Note:** In Stable Diffusion 2.0, the second-to-last layer is used by default. Do not specify the `clip_skip` option.

## Training at Non-Square Resolutions

Stable Diffusion was originally trained at 512×512 resolution. This script extends training to resolutions like 256×1024 or 384×640. This reduces cropped areas and enhances the relationship between prompts and images. Training resolutions are adjusted vertically and horizontally in 64-pixel increments, keeping the total pixel count (memory usage) within the specified resolution.

While machine learning typically requires uniform input sizes, consistency is only required within each batch. NovelAI's bucketing method classifies training data into buckets based on aspect ratio, enabling batch-level size consistency.

## Extending Token Length from 75 to 225

Stable Diffusion supports a maximum of 75 tokens (77 including start and end tokens). This script extends support to 225 tokens by splitting text into three segments, processing them through CLIP, and concatenating the results.

> **Note:** The implementation works but its reliability remains unclear. This custom solution was developed due to a lack of references, particularly for v2.0.

# Training Steps

Follow the repository README to set up the environment.

## Preparing Data

Refer to [Preparing Training Data](./train_README-ja.md). Fine-tuning supports metadata-based fine-tuning only.

## Running Training

Run the script with the following example command. Modify each line as needed for memory efficiency:

```
accelerate launch --num_cpu_threads_per_process 1 fine_tune.py 
    --pretrained_model_name_or_path=<path_to_ckpt_or_safetensors_or_diffusers_model_directory> 
    --output_dir=<output_folder_for_trained_model>  
    --output_name=<output_model_filename> 
    --dataset_config=<path_to_dataset_toml_file> 
    --save_model_as=safetensors 
    --learning_rate=5e-6 --max_train_steps=10000 
    --use_8bit_adam --xformers --gradient_checkpointing
    --mixed_precision=fp16
```

### Key Options

- `pretrained_model_name_or_path`: Specifies the model to fine-tune. Accepts Stable Diffusion `.ckpt`, `.safetensors`, local Diffusers models, or Diffusers model IDs (e.g., `"stabilityai/stable-diffusion-2"`).
- `output_dir`: Folder to save the fine-tuned model.
- `output_name`: File name for the fine-tuned model (without extension).
- `save_model_as`: Save model in `safetensors` format.
- `dataset_config`: Path to a `.toml` file with batch size set to 1 initially.
- `max_train_steps`: Total training steps (e.g., 10,000).
- `learning_rate`: Specifies the learning rate (e.g., `5e-6`).
- `mixed_precision`: Use `"fp16"` for reduced memory usage. Use `"bf16"` if supported.
- `xformers`: Use xformers' CrossAttention for memory efficiency.

Increase batch size in the `.toml` file (e.g., to `4`) for improved speed and potential accuracy if memory permits.

### Common Options

- Training Stable Diffusion 2.x or derived models.
- Using models designed with `clip_skip` values of 2 or higher.
- Training captions exceeding 75 tokens.

### Batch Size and Memory Usage

Memory consumption is higher compared to LoRA-like methods. Adjust `train_batch_size` for your GPU memory.

### Learning Rates

Learning rates between `1e-6` and `5e-6` are typical. Refer to other fine-tuning examples for guidance.

## Alternative Command for Older Dataset Formats

Specify resolution and batch size via command-line options as follows:

```
accelerate launch --num_cpu_threads_per_process 1 fine_tune.py 
    --pretrained_model_name_or_path=model.ckpt 
    --in_json meta_lat.json 
    --train_data_dir=train_data 
    --output_dir=fine_tuned 
    --shuffle_caption 
    --train_batch_size=1 --learning_rate=5e-6 --max_train_steps=10000 
    --use_8bit_adam --xformers --gradient_checkpointing
    --mixed_precision=bf16
    --save_every_n_epochs=4
```

# Additional Fine-Tuning Options

For a comprehensive list of options, refer to the separate documentation.

## `train_text_encoder`

Includes the Text Encoder in training, slightly increasing memory usage. Useful for small datasets (e.g., DreamBooth).

## `diffusers_xformers`

Uses Diffusers' xformers implementation. Hypernetwork training is not supported with this option.
