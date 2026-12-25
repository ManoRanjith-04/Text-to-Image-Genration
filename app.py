# Libraries
import os
import spaces
import re
import json
import traceback
from pathlib import Path
from functools import lru_cache
from collections import Counter
import numpy as np
import pandas as pd
import gradio as gr
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision.datasets import Flowers102
from transformers import AutoTokenizer, AutoModel
from diffusers import StableDiffusionPipeline


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).parent

MODEL_DIR = ROOT_DIR / "models"
LORA_DIR = MODEL_DIR / "flower_lora"

OUTPUT_DIR = ROOT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FLOWERS102_DIR = ROOT_DIR / "data" / "flowers102"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

SD_MODEL_ID = "runwayml/stable-diffusion-v1-5"
TEXT_MODEL_ID = "distilbert-base-uncased"

LATENT_DIM = 100
IMAGE_SIZE = 28
NUM_CLASSES = 2

CLASS_NAMES = ["Square", "Circle"]

GAN_NAMES = [
    "Attention cGAN"
]

GAN_CHECKPOINTS = {
    "Attention cGAN":
        MODEL_DIR / "attention_cgan_fresh_generator.pth"
}

CLASSIFIER_PATH = (
    MODEL_DIR / "independent_shape_classifier.pth"
)

METRICS_PATH = (
    MODEL_DIR / "task6_fresh_gan_comparison.csv"
)

SUMMARY_PATH = (
    MODEL_DIR / "task6_evaluation_summary.json"
)

LORA_WEIGHT_FILE = (
    LORA_DIR / "pytorch_lora_weights.safetensors"
)

print("Device:", DEVICE)
print("Model directory:", MODEL_DIR)


# ============================================================
# 2. GAN ARCHITECTURES
# These architectures match the Task 6 training code.
# ============================================================

class Generator(nn.Module):

    def __init__(self, latent_dim=100, num_classes=2):

        super().__init__()

        self.label_embedding = nn.Embedding(
            num_classes, 50
        )

        self.fc = nn.Sequential(
            nn.Linear(latent_dim + 50, 128 * 7 * 7),
            nn.BatchNorm1d(128 * 7 * 7),
            nn.ReLU(True)
        )

        self.conv_blocks = nn.Sequential(

            nn.ConvTranspose2d(
                128, 64,
                kernel_size=4,
                stride=2,
                padding=1
            ),

            nn.BatchNorm2d(64),
            nn.ReLU(True),

            nn.ConvTranspose2d(
                64, 1,
                kernel_size=4,
                stride=2,
                padding=1
            ),

            nn.Tanh()
        )

    def forward(self, noise, labels):

        label_vectors = self.label_embedding(labels)

        x = torch.cat(
            [noise, label_vectors],
            dim=1
        )

        x = self.fc(x)

        x = x.view(-1, 128, 7, 7)

        return self.conv_blocks(x)


# ------------------------------------------------------------
# Improved Generator
# ------------------------------------------------------------

class ImprovedGenerator(nn.Module):

    def __init__(
        self,
        latent_dim=100,
        num_classes=2,
        embed_dim=50
    ):

        super().__init__()

        self.label_embedding = nn.Embedding(
            num_classes, embed_dim
        )

        self.fc = nn.Sequential(
            nn.Linear(
                latent_dim + embed_dim,
                256 * 7 * 7
            ),
            nn.BatchNorm1d(256 * 7 * 7),
            nn.ReLU(True)
        )

        self.model = nn.Sequential(

            nn.Upsample(
                scale_factor=2,
                mode="nearest"
            ),

            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),

            nn.Upsample(
                scale_factor=2,
                mode="nearest"
            ),

            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),

            nn.Conv2d(64, 1, 3, padding=1),
            nn.Tanh()
        )

    def forward(self, noise, labels):

        label_vector = self.label_embedding(labels)

        x = torch.cat(
            [noise, label_vector],
            dim=1
        )

        x = self.fc(x).view(-1, 256, 7, 7)

        return self.model(x)


# ------------------------------------------------------------
# Self-Attention
# ------------------------------------------------------------

class SelfAttention(nn.Module):

    def __init__(self, in_channels):

        super().__init__()

        self.query = nn.Conv2d(
            in_channels,
            in_channels // 8,
            kernel_size=1
        )

        self.key = nn.Conv2d(
            in_channels,
            in_channels // 8,
            kernel_size=1
        )

        self.value = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=1
        )

        self.gamma = nn.Parameter(
            torch.zeros(1)
        )

    def forward(self, x):

        batch_size, channels, height, width = x.size()

        query = self.query(x).view(
            batch_size,
            -1,
            height * width
        ).permute(0, 2, 1)

        key = self.key(x).view(
            batch_size,
            -1,
            height * width
        )

        attention = F.softmax(
            torch.bmm(query, key),
            dim=-1
        )

        value = self.value(x).view(
            batch_size,
            channels,
            height * width
        )

        output = torch.bmm(
            value,
            attention.permute(0, 2, 1)
        )

        output = output.view(
            batch_size,
            channels,
            height,
            width
        )

        return self.gamma * output + x


# ------------------------------------------------------------
# Attention Generator
# ------------------------------------------------------------

class AttentionGenerator(nn.Module):

    def __init__(
        self,
        noise_dim=100,
        num_classes=2,
        embed_dim=50
    ):

        super().__init__()

        self.label_embedding = nn.Embedding(
            num_classes,
            embed_dim
        )

        self.fc = nn.Linear(
            noise_dim + embed_dim,
            128 * 7 * 7
        )

        self.attention = SelfAttention(128)

        self.model = nn.Sequential(

            nn.ConvTranspose2d(
                128, 64,
                kernel_size=4,
                stride=2,
                padding=1
            ),

            nn.BatchNorm2d(64),
            nn.ReLU(True),

            nn.ConvTranspose2d(
                64, 1,
                kernel_size=4,
                stride=2,
                padding=1
            ),

            nn.Tanh()
        )

    def forward(self, noise, labels):

        label_embedding = self.label_embedding(labels)

        x = torch.cat(
            [noise, label_embedding],
            dim=1
        )

        x = self.fc(x)

        x = x.view(-1, 128, 7, 7)

        x = self.attention(x)

        return self.model(x)


# ============================================================
# 3. INDEPENDENT SHAPE CLASSIFIER
# Matches the Task 6 classifier architecture.
# ============================================================

class ShapeClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Linear(128, 2)

    def forward(self, x):

        x = self.features(x)

        return self.classifier(x.flatten(1))


# ============================================================
# 4. LOAD GAN CHECKPOINTS
# ============================================================

def load_checkpoint(path):

    if not path.exists():

        raise FileNotFoundError(
            f"Required model checkpoint is missing: {path}"
        )

    try:

        return torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

    except TypeError:

        return torch.load(
            path,
            map_location="cpu"
        )


def load_gan_models():

    models = {}

    architectures = {
        "Attention cGAN": AttentionGenerator(
            LATENT_DIM, NUM_CLASSES
        )
    }

    for name, model in architectures.items():

        checkpoint_path = GAN_CHECKPOINTS[name]

        state_dict = load_checkpoint(checkpoint_path)

        model.load_state_dict(
            state_dict,
            strict=True
        )

        model = model.to(DEVICE)
        model.eval()

        models[name] = model

        print("Loaded:", name)

    return models


GAN_MODELS = load_gan_models()


# ============================================================
# 5. LOAD INDEPENDENT CLASSIFIER
# ============================================================

shape_classifier = None

if CLASSIFIER_PATH.exists():

    shape_classifier = ShapeClassifier()

    classifier_state = load_checkpoint(
        CLASSIFIER_PATH
    )

    shape_classifier.load_state_dict(
        classifier_state,
        strict=True
    )

    shape_classifier = shape_classifier.to(DEVICE)
    shape_classifier.eval()

    print("Independent classifier loaded.")

else:

    print(
        "WARNING: Classifier checkpoint not found. "
        "GAN candidate reranking will be disabled."
    )


# Load calibrated geometry threshold
geometry_threshold = None

if SUMMARY_PATH.exists():

    with open(SUMMARY_PATH, "r") as file:

        task6_summary = json.load(file)

    geometry_threshold = task6_summary.get(
        "geometry_threshold"
    )

    print(
        "Geometry threshold:",
        geometry_threshold
    )


# ============================================================
# 6. LOAD DISTILBERT
# ============================================================

@lru_cache(maxsize=1)
def load_text_model():

    tokenizer = AutoTokenizer.from_pretrained(
        TEXT_MODEL_ID
    )

    model = AutoModel.from_pretrained(
        TEXT_MODEL_ID
    )

    model = model.to(DEVICE)
    model.eval()

    return tokenizer, model


def preprocess_and_embed(prompt):

    if not isinstance(prompt, str) or not prompt.strip():

        raise ValueError(
            "Please enter a valid text prompt."
        )

    cleaned = re.sub(
        r"\s+",
        " ",
        prompt.strip()
    ).lower()

    tokenizer, model = load_text_model()

    encoded = tokenizer(
        cleaned,
        padding="max_length",
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

    encoded = {
        key: value.to(DEVICE)
        for key, value in encoded.items()
    }

    with torch.inference_mode():

        outputs = model(**encoded)

    token_embeddings = outputs.last_hidden_state

    attention_mask = encoded[
        "attention_mask"
    ].unsqueeze(-1)

    sentence_embedding = (
        (token_embeddings * attention_mask).sum(dim=1)
        / attention_mask.sum(dim=1).clamp(min=1)
    )

    tokens = tokenizer.convert_ids_to_tokens(
        encoded["input_ids"][0]
    )

    embedding_values = (
        sentence_embedding.detach()
        .cpu()
        .squeeze(0)
        .numpy()
    )

    embedding_info = {

        "cleaned_prompt": cleaned,

        "model": TEXT_MODEL_ID,

        "tokens": tokens[:30],

        "token_count": int(
            encoded["attention_mask"].sum().item()
        ),

        "token_embedding_shape": list(
            token_embeddings.shape
        ),

        "sentence_embedding_shape": list(
            sentence_embedding.shape
        ),

        "embedding_dimension": int(
            embedding_values.shape[0]
        ),

        "first_12_embedding_values": np.round(
            embedding_values[:12],
            5
        ).tolist()
    }

    return cleaned, embedding_info


# ============================================================
# 7. LOAD STABLE DIFFUSION + FLOWER LORA
# The model ID, LoRA weights and generation settings
# are retained from the working Colab implementation.
# ============================================================

@lru_cache(maxsize=1)
def load_stable_diffusion():

    if not LORA_WEIGHT_FILE.exists():

        raise FileNotFoundError(
            f"Flower LoRA weights not found: {LORA_WEIGHT_FILE}"
        )

    dtype = (
        torch.float16
        if torch.cuda.is_available()
        else torch.float32
    )

    print("Loading Stable Diffusion v1.5...")

    pipe = StableDiffusionPipeline.from_pretrained(
        SD_MODEL_ID,
        torch_dtype=dtype,
        safety_checker=None,
        token=os.getenv("HF_TOKEN")
    )

    pipe = pipe.to(DEVICE)

    pipe.load_lora_weights(
        str(LORA_DIR),
        weight_name="pytorch_lora_weights.safetensors",
        adapter_name="flower_lora"
    )

    pipe.set_adapters(
        ["flower_lora"],
        adapter_weights=[1.0]
    )

    if callable(
        getattr(pipe, "enable_vae_slicing", None)
    ):

        pipe.enable_vae_slicing()

    elif callable(
        getattr(pipe.vae, "enable_slicing", None)
    ):

        pipe.vae.enable_slicing()

    if callable(
        getattr(pipe, "enable_attention_slicing", None)
    ):

        pipe.enable_attention_slicing()

    print("Stable Diffusion + Flower LoRA loaded.")

    return pipe


# ============================================================
# 8. GAN PROMPT INTERPRETATION
# ============================================================

def prompt_to_shape_class(prompt):

    prompt = prompt.lower()

    has_square = bool(
        re.search(r"\b(square|squares|box)\b", prompt)
    )

    has_circle = bool(
        re.search(r"\b(circle|circles|round|circular)\b", prompt)
    )

    if has_square and has_circle:

        raise ValueError(
            "Please request one shape at a time: square or circle."
        )

    if has_square:

        return 0

    if has_circle:

        return 1

    raise ValueError(
        "For GAN generation, include the word 'square' or 'circle'."
    )


# ============================================================
# 9. GAN IMAGE QUALITY SELECTION
# Classifier-guided best-of-N candidate selection.
# This does not retrain or modify the GAN.
# ============================================================

def calculate_fill_ratio(image_tensor):

    image = image_tensor.detach().float()

    mask = image > 0

    coords = torch.nonzero(mask)

    if coords.numel() == 0:

        return 0.0

    height = (
        coords[:, 0].max() -
        coords[:, 0].min() + 1
    ).item()

    width = (
        coords[:, 1].max() -
        coords[:, 1].min() + 1
    ).item()

    bbox_area = max(height * width, 1)

    return float(
        mask.sum().item() / bbox_area
    )


def tensor_to_pil(image_tensor):

    image = (
        (image_tensor.detach().cpu().squeeze() + 1) / 2
    ).clamp(0, 1)

    image_array = (
        image.numpy() * 255
    ).astype(np.uint8)

    image = Image.fromarray(
        image_array,
        mode="L"
    )

    # Nearest-neighbor enlargement preserves the
    # original 28x28 pixels without adding fake detail.
    image = image.resize(
        (560, 560),
        Image.Resampling.NEAREST
    )

    return image.convert("RGB")


@torch.inference_mode()
def generate_gan_image(
    model_name,
    class_id,
    seed=42,
    candidates=12
):

    model = GAN_MODELS[model_name]

    model.eval()

    candidates = max(
        1,
        min(int(candidates), 32)
    )

    rng = torch.Generator(
        device=DEVICE
    ).manual_seed(int(seed))

    noise = torch.randn(
        candidates,
        LATENT_DIM,
        generator=rng,
        device=DEVICE
    )

    labels = torch.full(
        (candidates,),
        int(class_id),
        dtype=torch.long,
        device=DEVICE
    )

    generated = model(
        noise,
        labels
    )

    selected_index = 0
    selection_message = (
        "Single GAN sample generated; no reranking."
    )

    # Classifier-guided selection
    if shape_classifier is not None and candidates > 1:

        shape_classifier.eval()

        logits = shape_classifier(generated)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        target_probability = probabilities[
            :,
            class_id
        ]

        scores = target_probability

        # Add calibrated geometry confidence when available
        if geometry_threshold is not None:

            ratios = torch.tensor(
                [
                    calculate_fill_ratio(image)
                    for image in generated
                ],
                device=DEVICE
            )

            square_confidence = torch.sigmoid(
                (ratios - float(geometry_threshold)) * 30
            )

            circle_confidence = 1 - square_confidence

            geometry_confidence = (
                square_confidence
                if class_id == 0
                else circle_confidence
            )

            scores = (
                0.65 * target_probability
                + 0.35 * geometry_confidence
            )

        selected_index = int(
            torch.argmax(scores).item()
        )

        selection_message = (
            f"Best-of-{candidates} classifier/geometry "
            "candidate selection applied. "
            "GAN weights were not modified."
        )

    selected_image = generated[
        selected_index
    ]

    classifier_probability = None

    if shape_classifier is not None:

        selected_logits = shape_classifier(
            selected_image.unsqueeze(0)
        )

        selected_probabilities = torch.softmax(
            selected_logits,
            dim=1
        )

        classifier_probability = float(
            selected_probabilities[0, class_id].item()
        )

    image = tensor_to_pil(
        selected_image
    )

    return (
        image,
        classifier_probability,
        selection_message
    )


# ============================================================
# 10. STABLE DIFFUSION GENERATION
# ============================================================

def generate_stable_diffusion(
    prompt,
    seed=42,
    steps=30,
    guidance=7.5
):

    pipe = load_stable_diffusion()

    random_generator = torch.Generator(
        device=DEVICE
    ).manual_seed(int(seed))

    with torch.inference_mode():

        result = pipe(
            prompt=prompt,
            negative_prompt=(
                "blurry, distorted, low quality, "
                "deformed petals, watermark"
            ),
            num_inference_steps=int(steps),
            guidance_scale=float(guidance),
            width=512,
            height=512,
            generator=random_generator
        )

    return result.images[0]


# ============================================================
# 11. GRADIO GENERATION CALLBACK
# ============================================================

@spaces.GPU
def gradio_generate(
    prompt,
    model_choice,
    seed,
    steps,
    guidance,
    candidates
):

    try:

        if not prompt or not prompt.strip():

            raise ValueError(
                "Please enter a prompt."
            )

        cleaned_prompt, embedding_info = (
            preprocess_and_embed(prompt)
        )

        seed = int(seed)

        # Stable Diffusion
        if model_choice == "Stable Diffusion + Flower LoRA":

            image = generate_stable_diffusion(
                prompt,
                seed=seed,
                steps=steps,
                guidance=guidance
            )

            status = (
                "Generated using Stable Diffusion v1.5 "
                "with your trained Flower LoRA."
            )

        # GAN models
        else:

            class_id = prompt_to_shape_class(
                cleaned_prompt
            )

            image, classifier_probability, selection_message = (
                generate_gan_image(
                    model_choice,
                    class_id,
                    seed=seed,
                    candidates=candidates
                )
            )

            status = (
                f"Model: {model_choice}\n"
                f"Requested shape: {CLASS_NAMES[class_id]}\n"
                f"{selection_message}"
            )

            if classifier_probability is not None:

                status += (
                    "\nIndependent classifier probability "
                    f"for requested class: "
                    f"{classifier_probability * 100:.2f}%"
                )

            status += (
                "\nNote: This is a per-image classifier score, "
                "not the model's measured evaluation accuracy."
            )

        safe_name = re.sub(
            r"[^a-zA-Z0-9]+",
            "_",
            model_choice
        ).strip("_").lower()

        image_path = (
            OUTPUT_DIR /
            f"{safe_name}_seed_{seed}.png"
        )

        image.save(image_path)

        status += (
            f"\nImage saved: {image_path.name}"
        )

        return (
            image,
            status,
            embedding_info
        )

    except Exception as error:

        raise gr.Error(
            f"{type(error).__name__}: {error}"
        )


# ============================================================
# 13. LOAD MEASURED GAN EVALUATION RESULTS
# ============================================================

if METRICS_PATH.exists():

    metrics_df = pd.read_csv(
        METRICS_PATH
    )

else:

    metrics_df = pd.DataFrame(
        columns=[
            "Model",
            "Independent Classifier Accuracy (%)",
            "Geometry Accuracy (%)",
            "Classifier Target >90%",
            "Geometry Target >90%"
        ]
    )


# ============================================================
# 14. PUBLIC DATASET ANALYSIS
# Oxford-IIIT Flowers-102
# Recreates the Task 4 analysis from the project notebook.
# ============================================================

FLOWERS_ANALYSIS_CACHE = None


def analyze_flowers102():

    global FLOWERS_ANALYSIS_CACHE

    if FLOWERS_ANALYSIS_CACHE is not None:

        return FLOWERS_ANALYSIS_CACHE

    split_names = [
        "train",
        "val",
        "test"
    ]

    summary = {}

    all_widths = []
    all_heights = []

    category_counts = Counter()

    for split_name in split_names:

        dataset = Flowers102(
            root=str(FLOWERS102_DIR),
            split=split_name,
            download=True
        )

        summary[
            f"{split_name.title()} images"
        ] = len(dataset)

        for image, label in dataset:

            category_counts[int(label)] += 1

            all_widths.append(
                image.width
            )

            all_heights.append(
                image.height
            )

    summary["Total images"] = sum(
        summary[f"{split.title()} images"]
        for split in split_names
    )

    summary["Number of categories"] = len(
        category_counts
    )

    summary["Minimum width"] = int(
        min(all_widths)
    )

    summary["Maximum width"] = int(
        max(all_widths)
    )

    summary["Average width"] = round(
        float(np.mean(all_widths)),
        2
    )

    summary["Minimum height"] = int(
        min(all_heights)
    )

    summary["Maximum height"] = int(
        max(all_heights)
    )

    summary["Average height"] = round(
        float(np.mean(all_heights)),
        2
    )

    category_df = pd.DataFrame(
        sorted(category_counts.items()),
        columns=[
            "Category",
            "Image_Count"
        ]
    )

    # Save dataset analysis outputs
    category_csv = (
        OUTPUT_DIR /
        "flowers102_category_distribution.csv"
    )

    category_df.to_csv(
        category_csv,
        index=False
    )

    summary_json = (
        OUTPUT_DIR /
        "flowers102_summary.json"
    )

    with open(
        summary_json,
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # Plot the 15 largest categories
    top_categories = category_df.nlargest(
        15,
        "Image_Count"
    ).sort_values(
        "Image_Count",
        ascending=True
    )

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.barh(
        top_categories["Category"].astype(str),
        top_categories["Image_Count"]
    )

    ax.set_title(
        "Flowers-102: Top 15 Categories by Image Count"
    )

    ax.set_xlabel("Number of Images")
    ax.set_ylabel("Category ID")

    ax.grid(
        axis="x",
        alpha=0.3
    )

    fig.tight_layout()

    FLOWERS_ANALYSIS_CACHE = (
        summary,
        category_df,
        fig,
        str(category_csv)
    )

    return FLOWERS_ANALYSIS_CACHE


def gradio_dataset_analysis():

    try:

        summary, category_df, fig, csv_path = (
            analyze_flowers102()
        )

        return (
            summary,
            category_df,
            fig,
            csv_path
        )

    except Exception as error:

        raise gr.Error(
            f"Dataset analysis failed: "
            f"{type(error).__name__}: {error}"
        )


# ============================================================
# 15. BUILD THE GRADIO INTERFACE
# ============================================================

with gr.Blocks(
    title="Integrated Text-to-Image Generation System"
) as demo:

    gr.Markdown(
        """
        # Integrated Text-to-Image Generation System

        This application integrates:

        - Stable Diffusion v1.5 with custom Flower LoRA
        - Attention Conditional GAN
        - DistilBERT text preprocessing and embeddings
        - Oxford-IIIT Flowers-102 public dataset analysis

        For GAN generation, prompts must specify either
        **square** or **circle**.
        """
    )

    # --------------------------------------------------------
    # TAB 1: IMAGE GENERATION
    # --------------------------------------------------------

    with gr.Tab("Generate Image"):

        with gr.Row():

            with gr.Column():

                prompt_input = gr.Textbox(
                    label="Enter your text prompt",
                    placeholder=(
                        "Example: A beautiful red flower with green leaves "
                        "or Generate a white square"
                    ),
                    lines=3
                )

                model_input = gr.Dropdown(
                    choices=[
                        "Stable Diffusion + Flower LoRA",
                        "Attention cGAN"
                    ],
                    value="Stable Diffusion + Flower LoRA",
                    label="Select Generation Model"
                )

                seed_input = gr.Number(
                    value=100,
                    precision=0,
                    label="Random Seed"
                )

                steps_input = gr.Slider(
                    minimum=10,
                    maximum=50,
                    value=30,
                    step=1,
                    label="Stable Diffusion Inference Steps"
                )

                guidance_input = gr.Slider(
                    minimum=1,
                    maximum=15,
                    value=7.5,
                    step=0.5,
                    label="Stable Diffusion Guidance Scale"
                )

                candidates_input = gr.Slider(
                    minimum=1,
                    maximum=32,
                    value=1,
                    step=1,
                    label="GAN Candidate Selection Count"
                )

                generate_button = gr.Button(
                    "Generate Image",
                    variant="primary"
                )

            with gr.Column():

                generated_output = gr.Image(
                    label="Generated Image",
                    type="pil"
                )

                generation_status = gr.Textbox(
                    label="Generation Status",
                    lines=7
                )

                embedding_output = gr.JSON(
                    label="DistilBERT Text Processing and Embeddings"
                )

        generate_button.click(
            fn=gradio_generate,
            inputs=[
                prompt_input,
                model_input,
                seed_input,
                steps_input,
                guidance_input,
                candidates_input
            ],
            outputs=[
                generated_output,
                generation_status,
                embedding_output
            ],
            concurrency_limit=1
        )

    # --------------------------------------------------------
    # TAB 2: PUBLIC DATASET ANALYSIS
    # --------------------------------------------------------

    with gr.Tab("Public Dataset Analysis"):

        gr.Markdown(
            """
            ## Oxford-IIIT Flowers-102 Dataset Analysis

            The analysis reports:
            - Number of images in each split
            - Total number of images
            - Number of flower categories
            - Minimum, maximum and average image dimensions
            - Category-wise image distribution
            """
        )

        analysis_button = gr.Button(
            "Analyze Public Flowers-102 Dataset",
            variant="primary"
        )

        analysis_summary = gr.JSON(
            label="Dataset Summary"
        )

        analysis_table = gr.Dataframe(
            label="Complete Category Distribution",
            interactive=False
        )

        analysis_plot = gr.Plot(
            label="Top 15 Categories"
        )

        analysis_download = gr.File(
            label="Download Category Distribution CSV"
        )

        analysis_button.click(
            fn=gradio_dataset_analysis,
            inputs=[],
            outputs=[
                analysis_summary,
                analysis_table,
                analysis_plot,
                analysis_download
            ],
            concurrency_limit=1
        )

        


# ============================================================
# 16. LAUNCH HUGGING FACE SPACE
# ============================================================

demo.queue()

if __name__ == "__main__":

    demo.launch()
