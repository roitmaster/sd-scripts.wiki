__The documentation is under update, so there may be errors in the descriptions.__

# About Training, Common Section

This repository supports model fine-tuning, DreamBooth, and LoRA, as well as Textual Inversion (including [XTI:P+](https://github.com/kohya-ss/sd-scripts/pull/327)). This document explains the common methods for preparing training data and options related to them.

# Overview

Please refer to the README of this repository beforehand to set up your environment.

The following topics are explained:

1. Preparing training data (new format using configuration files)
2. A brief explanation of terms used in training
3. Previous format (specifying via the command line without configuration files)
4. Generating sample images during training
5. Common, frequently used options across scripts
6. Preparing metadata for fine-tuning: including captioning and others

Executing only point 1 will make it possible to start training (refer to the documentation of each script for more details). Please refer to points 2 and onwards as needed.

# Preparing Training Data

Prepare the training data image files in any folder (multiple folders are allowed). Supported formats include `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`. Generally, no preprocessing like resizing is required.

However, we recommend not using images that are extremely smaller than the training resolution (which will be explained later), or enlarging them beforehand using super-resolution AI tools. Also, images that are significantly larger than the typical 3000x3000 pixel range may cause errors, so please shrink them before use.

When training, the image data must be organized and specified to the script. Depending on factors like the number of images, what is being trained, and whether captions (image descriptions) are available, the training data can be specified in different ways. The following methods exist (note that these names are specific to this repository and not common terms). Regularized images will be discussed later.

1. DreamBooth, class+identifier method (regularized images can be used)

    This method trains by associating a specific word (identifier) with the training target. No caption is required. For example, when training a specific character, it’s easy since no caption is needed, but all elements like hairstyle, clothing, and background are associated with the identifier, which may lead to situations where the clothes cannot be changed in the generated image, etc.

2. DreamBooth, caption method (regularized images can be used)

    A text file with captions for each image is provided for training. For example, when training a specific character, you can separate the character from other elements by including details in the captions (e.g., "Character A in white clothes," "Character A in red clothes"), which is expected to allow the model to focus on learning just the character.

3. Fine-tuning method (regularized images cannot be used)

    Captions are summarized in a metadata file in advance. This method supports managing tags and captions separately and caching latents for faster training (both of which are explained in separate documents). Although it is called fine-tuning, it can also be used for other purposes.

The combinations of what to train and the methods available are as follows:

| Training Target or Method | Script | DB / class+identifier | DB / caption | Fine-tuning |
|--------------------------|--------|-----------------------|--------------|-------------|
| Fine-tune a model         | `fine_tune.py` | x | x | o |
| Train with DreamBooth     | `train_db.py`  | o | o | x |
| LoRA                      | `train_network.py` | o | o | o |
| Textual Inversion         | `train_textual_inversion.py` | o | o | o |

## Which Method to Choose

For LoRA and Textual Inversion, if you want an easier training method without preparing caption files, DreamBooth class+identifier is recommended. If captions are available, DreamBooth caption method would be ideal. If you have many training images and will not use regularized images, the fine-tuning method should also be considered.

The same applies to DreamBooth, but the fine-tuning method cannot be used here. In the case of fine-tuning, only the fine-tuning method can be used.
# Specification Methods for Each Approach

In this section, we will only explain the typical patterns for each specification method. For more detailed specifications, please refer to [Dataset Configuration](./config_README-ja.md).

# DreamBooth, class+identifier Method (Regularization Images Allowed)

In this method, each image is learned as the same thing as being captioned with a `class identifier` (e.g., `shs dog`).

## step 1. Decide on the identifier and class

Decide on the word identifier to associate with the target you want to train and the class it belongs to.

(There are various terms like instance, but for simplicity, we’ll follow the original paper.)

Here's a brief explanation (please do further research).

The class is the general category of the target being trained. For example, if you want to train a specific breed of dog, the class would be "dog." For anime characters, it could be "boy" or "girl," or "1boy" or "1girl" depending on the model.

The identifier is used to distinguish and train the target. It can be any word, but according to the original paper, it’s better to use a rare word that is 3 characters or less and will become one token with the tokenizer.

By using the identifier and class, for example, by learning the model with "shs dog," the model can distinguish and learn the target from the class.

During image generation, by using "shs dog," images of the learned breed will be generated.

(For reference, here are some identifiers I've recently used: `shs sts scs cpc coc cic msm usu ici lvl cic dii muk ori hru rik koo yos wny`, etc. Ideally, it should be one that is not included in the Danbooru Tags.)

## step 2. Decide whether or not to use regularization images, and if so, generate them

Regularization images are used to prevent the entire class from being influenced by the target being trained (language drift). If you don’t use regularization images, for example, if you train a specific character with `shs 1girl`, just using the `1girl` prompt can generate an image similar to that character. This happens because `1girl` is included in the training captions.

By training with both the target images and regularization images, the class stays as the class, and when the identifier is added to the prompt, only the target is generated.

If you want to generate only a specific character with LoRA or DreamBooth, you don’t need to use regularization images.

For Textual Inversion, regularization images are generally unnecessary (since nothing is learned if the token string used for training is not included in the caption).

Regularization images are usually generated by using the class name in the model, such as generating an image with `1girl`. However, if the quality of the generated images is poor, you can experiment with prompts or use additional images downloaded from the web.

(Regularization images will also be learned, so their quality affects the model.)

Typically, it’s recommended to prepare several hundred images (if the number is too small, the class images won’t generalize, and the model will end up learning those features instead).

If you use generated images, usually, the size of the generated images should match the learning resolution (more specifically, the bucket resolution, as described later).

## step 2. Configure the Settings File

Create a text file with a `.toml` extension. For example, the following would be the format:

(Note that lines beginning with `#` are comments, so you can either copy-paste this as is or delete them.)

```
[general]
enable_bucket = true                        # Use Aspect Ratio Bucketing or not

[[datasets]]
resolution = 512                            # Training resolution
batch_size = 4                              # Batch size

  [[datasets.subsets]]
  image_dir = 'C:\hoge'                     # Specify the folder containing training images
  class_tokens = 'hoge girl'                # Specify the identifier class
  num_repeats = 10                          # Number of repeats for training images

  # Only include the following if using regularization images. Delete if not using.
  [[datasets.subsets]]
  is_reg = true
  image_dir = 'C:\reg'                      # Specify the folder containing regularization images
  class_tokens = 'girl'                     # Specify the class
  num_repeats = 1                           # Number of repeats for regularization images, usually 1
```

In general, you only need to modify the following parts to start training:

1. Training Resolution

    Specify a single value for a square (e.g., `512` for 512x512), or two values separated by commas for width and height (e.g., `[512,768]` for 512x768). The default resolution for SD1.x is 512. Larger resolutions like `[512,768]` might help reduce issues with generating tall or wide images. For SD2.x, the resolution is usually `768`.

2. Batch Size

    Specify how many data items to train simultaneously. This will depend on your GPU's VRAM size and the training resolution. It may change for fine-tuning, DreamBooth, LoRA, etc., so check the documentation for each script.

3. Folder Specification

    Specify the folder containing the training images and regularization images (if used). Specify the folder that contains the images.

4. Identifier and Class Specification

    As shown in the sample above.

5. Repeat Count

    As explained below.

### Repeat Count

Repeat counts are used to balance the number of regularization images and training images. Since the number of regularization images will usually be higher, repeat the training images to match the number, allowing for a 1-to-1 ratio during training.

The repeat count should be specified as:  
`training_image_repeat_count × number_of_training_images ≥ regularization_image_repeat_count × number_of_regularization_images`

(1 epoch is the total data after one full pass, which equals `training_image_repeat_count × number_of_training_images`. If there are more regularization images than that, the extra regularization images will not be used.)

## step 3. Start Training

Refer to the relevant documentation for training.

# DreamBooth, Caption Method (Regularization Images Allowed)

In this method, each image is learned with captions.

## step 1. Prepare Caption Files

For the training image folder, place caption files with the same name as the images, but with the `.caption` extension (this can be changed in the settings). Each file should contain just one line. Use `UTF-8` encoding.

## step 2. Decide whether or not to use regularization images, and if so, generate them

This is the same as with the class+identifier format. Note that captions can also be added to regularization images, but this is usually unnecessary.

## step 2. Configure the Settings File

Create a text file with a `.toml` extension. For example, the following would be the format:

```
[general]
enable_bucket = true                        # Use Aspect Ratio Bucketing or not

[[datasets]]
resolution = 512                            # Training resolution
batch_size = 4                              # Batch size

  [[datasets.subsets]]
  image_dir = 'C:\hoge'                     # Specify the folder containing training images
  caption_extension = '.caption'            # Specify the caption file extension (change if using .txt)
  num_repeats = 10                          # Number of repeats for training images

  # Only include the following if using regularization images. Delete if not using.
  [[datasets.subsets]]
  is_reg = true
  image_dir = 'C:\reg'                      # Specify the folder containing regularization images
  class_tokens = 'girl'                     # Specify the class
  num_repeats = 1                           # Number of repeats for regularization images, usually 1
```

In general, you only need to modify the following parts to start training. Any parts without specific instructions are the same as with the class+identifier method:

1. Training Resolution
1. Batch Size
1. Folder Specification
1. Caption File Extension

    You can specify any extension for the caption files.
1. Repeat Count

## step 3. Start Training

Refer to the relevant documentation for training.

# Fine-Tuning Method

## step 1. Prepare Metadata

Metadata refers to the file that contains the captions and tags. The file is in `.json` format. Instructions on how to create this file will be at the end of this document.

## step 2. Configure the Settings File

Create a text file with a `.toml` extension. For example, the following would be the format:

```
[general]
shuffle_caption = true
keep_tokens = 1

[[datasets]]
resolution = 512                                    # Training resolution
batch_size = 4                                      # Batch size

  [[datasets.subsets]]
  image_dir = 'C:\piyo'                             # Specify the folder containing training images
  metadata_file = 'C:\piyo\piyo_md.json'            # Specify the metadata file
```

In general, you only need to modify the following parts to start training. Any parts without specific instructions are the same as with the DreamBooth, class+identifier method:

1. Training Resolution
1. Batch Size
1. Folder Specification
1. Metadata File Name

    Specify the metadata file created using the method described later.
## Step 3: Training

Please refer to the respective documents for training.

# A brief explanation of commonly used terms in training

Details are omitted, and I don't fully understand them either, so please research them individually.

## Fine Tuning

Fine tuning refers to training and fine-tuning a model. The meaning changes depending on the usage, but in the narrow sense, fine tuning refers to training the model with images and captions in the case of Stable Diffusion. DreamBooth can be seen as a special way of narrow fine tuning. In the broader sense, fine tuning includes methods such as LoRA, Textual Inversion, and Hypernetworks, which involve training the model in various ways.

## Step

In simple terms, one step is when the model is computed once with the training data. "Passing the caption of the training data to the current model, comparing the resulting image with the training data image, and making slight adjustments to the model to match the training data" constitutes one step.

## Batch Size

The batch size specifies how many pieces of data to compute at once in one step. Computing in batches increases the speed. It is also generally said that accuracy improves as the batch size increases.

The total number of data used for training is `batch size × steps`. Therefore, it is better to reduce the number of steps when increasing the batch size.

(However, for example, "batch size 1 for 1600 steps" and "batch size 4 for 400 steps" will not yield the same results. With the same learning rate, the latter will generally be undertrained. Consider increasing the learning rate slightly (for example, `2e-6`), or adjusting the number of steps to 500 to fine-tune the settings.)

Increasing the batch size will consume more GPU memory. If the memory is insufficient, errors will occur, and if the system is near its limit, training speed may decrease. It’s advisable to check memory usage using Task Manager or the `nvidia-smi` command and adjust accordingly.

By the way, "batch" means "a chunk of data."

## Learning Rate

In simple terms, the learning rate indicates how much the model is changed in each step. A larger value will speed up learning, but may result in the model being destroyed or not reaching the optimal state. A smaller value will slow down learning, and may also fail to reach the optimal state.

The learning rate varies greatly depending on whether you're using fine tuning, DreamBooth, or LoRA, and it also changes with the training data, model you wish to train, batch size, and number of steps. Start with a general value and adjust as you monitor the learning process.

By default, the learning rate is fixed throughout the entire training. The scheduler can be used to adjust how the learning rate changes, and this will affect the results.

## Epoch

An epoch refers to when the training data has been processed once (i.e., when the data has completed one cycle). When the specified number of repetitions is complete, the data goes through one full cycle, which counts as one epoch.

The number of steps in one epoch is basically `number of data items ÷ batch size`, but using Aspect Ratio Bucketing slightly increases the number of steps (because data from different buckets cannot be included in the same batch).

## Aspect Ratio Bucketing

Stable Diffusion v1 is trained with 512x512 resolution, but it can also train with other resolutions like 256x1024 or 384x640. This reduces the amount of cropping and helps the model better learn the relationship between captions and images.

Since the model can train at arbitrary resolutions, there is no need to unify the aspect ratio of the image data beforehand.

This can be toggled on or off in the settings, and in the configuration examples provided so far, it is enabled (`true`).

The learning resolution will be adjusted in 64-pixel increments (default, changeable) along both the height and width, within the limits of the given resolution area (i.e., memory usage).

In machine learning, it is common to unify input sizes, but there are no strict requirements. As long as the batch is unified within the same batch, it should work. NovelAI's bucketing refers to pre-classifying the teacher data into learning resolutions based on aspect ratios, and then creating batches with images from the same bucket to ensure uniformity in batch image sizes.

# Previous Specification Format (using command-line options instead of configuration files)

This is the method of specifying parameters through command-line options without using the `.toml` file. It includes DreamBooth class+identifier style, DreamBooth caption style, and fine tuning style.

## DreamBooth, class+identifier Style

Specify the number of repetitions using the folder name. The `train_data_dir` and `reg_data_dir` options are used.

### Step 1: Prepare Training Images

Create a folder to store the training images. __Within that folder__, create directories with the following names:

``` `<repetition_count>_<identifier> <class>`

Make sure not to forget the `_` in between.

For example, if you're repeating data 20 times with the prompt "sls frog," the folder name should be "20_sls frog." It will look like this:

![image](https://user-images.githubusercontent.com/52813779/210770636-1c851377-5936-4c15-90b7-8ac8ad6c2074.png)

### Training Multiple Classes and Multiple Targets (Identifiers)

This method is simple: inside the training image folder, create multiple folders with the format `repetition_count_<identifier> <class>`. Similarly, create multiple folders in the regularization image folder with the format `repetition_count_<class>`.

For example, if you want to train both "sls frog" and "cpc rabbit" simultaneously, the folder structure will look like this:

![image](https://user-images.githubusercontent.com/52813779/210777933-a22229db-b219-4cd8-83ca-e87320fc4192.png)

If there is one class but multiple targets, the regularization image folder can remain a single folder. For example, with characters A and B in "1girl," the structure would be:

- train_girls
  - 10_sls 1girl
  - 10_cpc 1girl
- reg_girls
  - 1_1girl

### Step 2: Prepare Regularization Images

This step is for using regularization images.

Create a folder to store the regularization images. __Within that folder__, create directories named `repetition_count_<class>`.

For example, if the prompt is "frog" and you’re not repeating the data (only once), the structure will look like this:

![image](https://user-images.githubusercontent.com/52813779/210770897-329758e5-3675-49f1-b345-c135f1725832.png)

### Step 3: Run the Training

Execute the training script. Use the `--train_data_dir` option to specify the parent folder of the training data (not the folder containing images themselves), and the `--reg_data_dir` option to specify the parent folder of the regularization images (not the folder containing images themselves).

## DreamBooth, Caption Method

For training images and regularization images, place caption files with the same file names as the images in the folders (extension `.caption` by default, but can be changed). The captions will be read from these files and used as prompts for training.

Note: The folder name (identifier class) will no longer be used in the training of these images.

The default caption file extension is `.caption`. You can change it using the `--caption_extension` option in the training script. The `--shuffle_caption` option will shuffle the parts of the caption separated by commas during training.

## Fine Tuning Method

Creating metadata is done in the same way as when using a configuration file. Specify the metadata file with the `in_json` option.

# Sample Output During Training

You can check the progress of the training by generating images using the model during training. The following options can be specified in the training script:

``` `--sample_every_n_steps` / `--sample_every_n_epochs`
    
    Specifies the number of steps or epochs to generate sample outputs. A sample will be output at this interval. If both are specified, the epoch count will take priority.

``` `--sample_at_first`
    
    Outputs a sample before training begins. This allows comparison with the state before training.

``` `--sample_prompts`

    Specifies a file containing prompts for sample output.

``` `--sample_sampler`

    Specifies which sampler to use for generating the sample outputs. The available options are:
    `'ddim', 'pndm', 'heun', 'dpmsolver', 'dpmsolver++', 'dpmsingle', 'k_lms', 'k_euler', 'k_euler_a', 'k_dpm_2', 'k_dpm_2_a'`.

To generate sample outputs, you need to prepare a text file with prompts. Each prompt should be written on one line.

For example, the file might look like this:

``` # prompt 1
masterpiece, best quality, 1girl, in white shirts, upper body, looking at viewer, simple background --n low quality, worst quality, bad anatomy,bad composition, poor, low effort --w 768 --h 768 --d 1 --l 7.5 --s 28

``` # prompt 2
masterpiece, best quality, 1boy, in business suit, standing at street, looking back --n low quality, worst quality, bad anatomy,bad composition, poor, low effort --w 576 --h 832 --d 2 --l 5.5 --s 40

Lines starting with `#` are comments. You can specify options for the generated images using commands like `--n`, `--w`, `--h`, `--d`, `--l`, and `--s` as follows:

- `--n`: Defines the negative prompt for the next section.
- `--w`: Specifies the width of the generated image.
- `--h`: Specifies the height of the generated image.
- `--d`: Specifies the seed for the generated image.
- `--l`: Specifies the CFG scale for the generated image.
- `--s`: Specifies the number of steps for generation.

# Commonly Used Options in Various Scripts

After script updates, documentation might not be fully updated. If that happens, you can use the `--help` option to check the available options.

## Specify the Model for Training

``` `--v2` / `--v_parameterization`
    
    If you are using Hugging Face's stable-diffusion-2-base model or a fine-tuned version of it (models that require the `v2-inference.yaml` configuration file during inference), specify the `--v2` option. For models such as stable-diffusion-2 or 768-v-ema.ckpt (models that require the `v2-inference-v.yaml` file), specify both `--v2` and `--v_parameterization`.

    Key changes in Stable Diffusion 2.0 include:

    1. Tokenizer used.
    2. Text Encoder and the output layer used (SD2.0 uses the second-to-last layer).
    3. Text Encoder output dimensions (768 -> 1024).
    4. U-Net structure (e.g., the number of heads in CrossAttention).
    5. v-parameterization (changes to the sampling method).

    The `v2` option enables changes 1-4, while `v_parameterization` enables change 5.

``` `--pretrained_model_name_or_path` 

    Specifies the model used for additional training. You can specify a checkpoint file for Stable Diffusion (.ckpt or .safetensors), a local directory for Diffusers, or a model ID from Diffusers (e.g., `"stabilityai/stable-diffusion-2"`).

## Training Settings

``` `--output_dir` 

    Specifies the folder to save the trained model.
    
``` `--output_name` 
    
    Specifies the model's filename, excluding the extension.
    
``` `--dataset_config` 

    Specifies a `.toml` file that describes the dataset configuration.

``` `--max_train_steps` / `--max_train_epochs`

    Specifies the number of steps or epochs to train. If both are specified, the epoch count takes priority.

``` `--mixed_precision`

    Use mixed precision training to save memory. Specify it like `--mixed_precision="fp16"`. It might reduce accuracy compared to standard precision but saves a significant amount of GPU memory.

    (On RTX30 series or later, you can also use `bf16`. Please ensure it matches the accelerate configuration during setup.)

``` `--gradient_checkpointing`

    Instead of calculating weights all at once, this option allows incremental calculations to reduce GPU memory usage. It won't affect accuracy but allows a larger batch size. It may reduce training speed but could potentially reduce overall training time due to a larger batch size.

``` `--xformers` / `--mem_eff_attn`

    Using the `xformers` option activates the CrossAttention from the xformers library. If xformers is not installed or causes errors (e.g., if `mixed_precision="no"`), use `mem_eff_attn` for memory-efficient CrossAttention (though slower than xformers).

``` `--clip_skip`
    
    By specifying `2`, you use the second-to-last layer output of the Text Encoder (CLIP). When omitted or set to `1`, the last layer is used. This is the default for SD2.0 models, so avoid using it during SD2.0 training.

    If the model was initially trained using the second-to-last layer, it's recommended to specify `2`. Otherwise, using the second-to-last layer could require more training data and time to achieve good results.

``` `--max_token_length`

    The default is 75. You can extend the token length for training by specifying `150` or `225` if working with longer captions.

    The training token extension may slightly differ from Automatic1111's Web UI (e.g., splitting logic), so it's recommended to train with `75` unless needed.

``` `--weighted_captions`

    Enabling this option activates weighted captions, similar to the Web UI's feature, and can be used with DreamBooth's token strings. Weighted captions allow syntax like `(abc)` or `[abc]`, and also support nesting. Avoid using commas within parentheses to ensure correct pairing during shuffle/dropout.

``` `--persistent_data_loader_workers`

    On Windows, this option significantly reduces the waiting time between epochs.

``` `--max_data_loader_n_workers`

    Specifies the number of worker processes for data loading. A higher number speeds up data loading and optimizes GPU utilization, but requires more memory. The default is `8` or one less than the number of CPU threads. If memory is limited or GPU usage is high, you may reduce it to `2` or `1`.

``` `--logging_dir` / `--log_prefix`

    These options control where training logs are stored. Specify the log directory with `logging_dir`, and use `log_prefix` to add a prefix to the log filenames. For example, use `--logging_dir=logs --log_prefix=db_style1_` for identification.

    To view the logs in TensorBoard, open a new command prompt and type:

``` `tensorboard --logdir=logs`

    Make sure you have TensorBoard installed, or install it with `pip install tensorboard`.

``` `--log_with` / `--log_tracker_name`

    These options allow saving training logs to platforms like `wandb` in addition to `tensorboard`. For more details, refer to [PR#428](https://github.com/kohya-ss/sd-scripts/pull/428).

``` `--noise_offset`

    This option improves image generation for darker or brighter results. Specifying a value like `0.1` is recommended.

``` `--adaptive_noise_scale` (experimental option)

    Adjusts the noise offset value based on the absolute mean of latents. This can be enabled by specifying both `--noise_offset` and `--adaptive_noise_scale`. The calculation formula is `noise_offset + abs(mean(latents, dim=(2,3))) * adaptive_noise_scale`.

    You can also specify negative values, in which case the noise offset will be clipped to zero or higher.

``` `--multires_noise_iterations` / `--multires_noise_discount`
    
    Configures multi-resolution noise (pyramid noise). Refer to [PR#471](https://github.com/kohya-ss/sd-scripts/pull/471) and [Multi-Resolution Paper](https://arxiv.org/abs/2304.04325).

``` `--random_crop`
    
    This option activates random cropping of images before resizing. It works well when training on very large datasets with varying image sizes.

``` `--enable_bucket` / `--bucket_resolution`
    
    When training with very large images or models, bucket resolution splits each batch into smaller pieces. For example, use `--bucket_resolution 1024` to train models with 1024-pixel resolution while using different input resolutions. If `--enable_bucket` is specified, this option is enabled by default.

