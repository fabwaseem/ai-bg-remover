"""
Background Remover API Server
A FastAPI-based REST API for removing backgrounds from images using RMBG-2.0 model.
"""

import os
import io
import uuid
import asyncio
import zipfile
import tempfile
import shutil
from pathlib import Path
from typing import List, Optional, Union
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

import torch
import uvicorn
from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, HttpUrl, Field
from PIL import Image
import requests
from transformers import AutoModelForImageSegmentation
from torchvision import transforms
from huggingface_hub import login, HfFolder
import logging
from dotenv import load_dotenv

# configure dotenv
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Config:
    """Configuration settings for the API server."""

    MODEL_NAME = "briaai/RMBG-2.0"
    OUTPUT_DIR = Path("output")
    TEMP_DIR = Path("temp")
    MAX_IMAGE_SIZE = 10 * 1024 * 1024  # 10MB
    SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
    MAX_BATCH_SIZE = 10
    SERVER_HOST = "0.0.0.0"
    SERVER_PORT = int(os.getenv("PORT", 8000))

    # Hugging Face authentication
    HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")

    @classmethod
    def setup_directories(cls):
        """Create necessary directories."""
        cls.OUTPUT_DIR.mkdir(exist_ok=True)
        cls.TEMP_DIR.mkdir(exist_ok=True)

    @classmethod
    def setup_hf_auth(cls):
        """Setup Hugging Face authentication."""
        if cls.HF_TOKEN:
            try:
                login(token=cls.HF_TOKEN, add_to_git_credential=False)
                logger.info("Hugging Face authentication successful")
                return True
            except Exception as e:
                logger.error(f"Hugging Face authentication failed: {e}")
                return False
        else:
            logger.warning("No Hugging Face token found. Set HF_TOKEN environment variable.")
            return False


class ImageProcessor:
    """Handles image processing operations using the RMBG-2.0 model."""

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.transform = transforms.Compose([
            transforms.Resize((1024, 1024)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        logger.info(f"Using device: {self.device}")

    async def load_model(self):
        """Load the background removal model."""
        try:
            # Setup Hugging Face authentication first
            if not Config.setup_hf_auth():
                raise RuntimeError("Hugging Face authentication required for gated model")

            logger.info("Loading RMBG-2.0 model...")
            torch.set_float32_matmul_precision("high")
            self.model = AutoModelForImageSegmentation.from_pretrained(
                Config.MODEL_NAME,
                trust_remote_code=True,
                token=Config.HF_TOKEN  # Explicitly pass token
            )
            self.model.to(self.device)
            self.model.eval()
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise RuntimeError(f"Model loading failed: {e}")

    def _validate_image(self, image: Image.Image) -> Image.Image:
        """Validate and convert image to RGB format."""
        if image.mode != "RGB":
            image = image.convert("RGB")
        return image

    def remove_background(self, image: Image.Image) -> Image.Image:
        """Remove background from a PIL image."""
        if self.model is None:
            raise RuntimeError("Model not loaded")

        try:
            image = self._validate_image(image)
            original_size = image.size

            # Prepare input tensor
            input_tensor = self.transform(image).unsqueeze(0).to(self.device)

            # Generate prediction
            with torch.no_grad():
                predictions = self.model(input_tensor)[-1].sigmoid().cpu()

            # Process mask
            mask = predictions[0].squeeze()
            mask_pil = transforms.ToPILImage()(mask)
            mask_resized = mask_pil.resize(original_size)

            # Apply alpha channel
            result_image = image.copy()
            result_image.putalpha(mask_resized)

            return result_image

        except Exception as e:
            logger.error(f"Background removal failed: {e}")
            raise RuntimeError(f"Processing failed: {e}")


class ImageHandler:
    """Handles image loading from various sources."""

    @staticmethod
    def load_from_bytes(image_bytes: bytes) -> Image.Image:
        """Load image from bytes."""
        try:
            return Image.open(io.BytesIO(image_bytes))
        except Exception as e:
            raise ValueError(f"Invalid image data: {e}")

    @staticmethod
    async def load_from_url(url: str) -> Image.Image:
        """Load image from URL."""
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()

            if len(response.content) > Config.MAX_IMAGE_SIZE:
                raise ValueError("Image too large")

            return Image.open(io.BytesIO(response.content))
        except requests.RequestException as e:
            raise ValueError(f"Failed to fetch image: {e}")
        except Exception as e:
            raise ValueError(f"Invalid image from URL: {e}")

    @staticmethod
    def validate_file_size(file: UploadFile):
        """Validate uploaded file size."""
        if hasattr(file, 'size') and file.size > Config.MAX_IMAGE_SIZE:
            raise ValueError(f"File too large. Max size: {Config.MAX_IMAGE_SIZE / (1024*1024):.1f}MB")


class BatchProcessor:
    """Handles batch processing of multiple images."""

    def __init__(self, processor: ImageProcessor):
        self.processor = processor
        self.executor = ThreadPoolExecutor(max_workers=4)

    def process_single_image(self, image_data: tuple) -> tuple:
        """Process a single image in batch."""
        filename, image_bytes = image_data
        try:
            image = ImageHandler.load_from_bytes(image_bytes)
            processed_image = self.processor.remove_background(image)

            # Save to bytes
            output_buffer = io.BytesIO()
            processed_image.save(output_buffer, format="PNG")
            output_buffer.seek(0)

            return filename, output_buffer.getvalue(), None
        except Exception as e:
            return filename, None, str(e)

    async def process_batch(self, files: List[UploadFile]) -> bytes:
        """Process multiple images and return zip file."""
        if len(files) > Config.MAX_BATCH_SIZE:
            raise ValueError(f"Too many files. Max: {Config.MAX_BATCH_SIZE}")

        # Prepare image data
        image_data = []
        for file in files:
            ImageHandler.validate_file_size(file)
            content = await file.read()
            base_name = Path(file.filename).stem
            image_data.append((f"{base_name}_no_bg.png", content))

        # Process images concurrently
        loop = asyncio.get_event_loop()
        futures = [
            loop.run_in_executor(self.executor, self.process_single_image, data)
            for data in image_data
        ]

        results = await asyncio.gather(*futures)

        # Create zip file
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
            for filename, processed_data, error in results:
                if processed_data:
                    zip_file.writestr(filename, processed_data)
                elif error:
                    logger.warning(f"Failed to process {filename}: {error}")

        zip_buffer.seek(0)
        return zip_buffer.getvalue()


# Pydantic models for API requests/responses
class URLRequest(BaseModel):
    url: HttpUrl = Field(..., description="URL of the image to process")


class ProcessingResponse(BaseModel):
    message: str
    processed_count: Optional[int] = None
    total_count: Optional[int] = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str


# Global instances
image_processor = ImageProcessor()
batch_processor = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan events."""
    # Startup
    Config.setup_directories()
    await image_processor.load_model()
    global batch_processor
    batch_processor = BatchProcessor(image_processor)
    logger.info("API server started successfully")

    yield

    # Shutdown
    logger.info("API server shutting down")


# Create FastAPI app
app = FastAPI(
    title="Background Remover API",
    description="A REST API for removing backgrounds from images using RMBG-2.0",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        model_loaded=image_processor.model is not None,
        device=image_processor.device
    )


@app.post("/remove-background")
async def remove_background_from_upload(
    file: UploadFile = File(..., description="Image file to process")
):
    """Remove background from uploaded image file."""
    try:
        # Validate file
        ImageHandler.validate_file_size(file)

        if not any(file.filename.lower().endswith(ext) for ext in Config.SUPPORTED_FORMATS):
            raise HTTPException(400, "Unsupported file format")

        # Process image
        content = await file.read()
        image = ImageHandler.load_from_bytes(content)
        processed_image = image_processor.remove_background(image)

        # Return processed image
        output_buffer = io.BytesIO()
        processed_image.save(output_buffer, format="PNG")
        output_buffer.seek(0)

        filename = f"{Path(file.filename).stem}_no_bg.png"

        return StreamingResponse(
            io.BytesIO(output_buffer.getvalue()),
            media_type="image/png",
            headers={"Content-Disposition": f"attachment; filename={filename}"}
        )

    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        logger.error(f"Processing error: {e}")
        raise HTTPException(500, "Internal processing error")


@app.post("/remove-background-url")
async def remove_background_from_url(request: URLRequest):
    """Remove background from image URL."""
    try:
        # Load and process image
        image = await ImageHandler.load_from_url(str(request.url))
        processed_image = image_processor.remove_background(image)

        # Return processed image
        output_buffer = io.BytesIO()
        processed_image.save(output_buffer, format="PNG")
        output_buffer.seek(0)

        filename = f"processed_image_{uuid.uuid4().hex[:8]}_no_bg.png"

        return StreamingResponse(
            io.BytesIO(output_buffer.getvalue()),
            media_type="image/png",
            headers={"Content-Disposition": f"attachment; filename={filename}"}
        )

    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        logger.error(f"URL processing error: {e}")
        raise HTTPException(500, "Internal processing error")


@app.post("/remove-background-batch")
async def remove_background_batch(
    files: List[UploadFile] = File(..., description="Multiple image files to process")
):
    """Remove background from multiple images and return as ZIP."""
    try:
        if not files:
            raise HTTPException(400, "No files provided")

        # Process batch
        zip_data = await batch_processor.process_batch(files)

        filename = f"processed_images_{uuid.uuid4().hex[:8]}.zip"

        return StreamingResponse(
            io.BytesIO(zip_data),
            media_type="application/zip",
            headers={"Content-Disposition": f"attachment; filename={filename}"}
        )

    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        logger.error(f"Batch processing error: {e}")
        raise HTTPException(500, "Internal processing error")


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Background Remover API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "single_upload": "/remove-background",
            "url_processing": "/remove-background-url",
            "batch_processing": "/remove-background-batch",
            "docs": "/docs"
        }
    }


def cleanup_temp_files():
    """Clean up temporary files (background task)."""
    try:
        if Config.TEMP_DIR.exists():
            shutil.rmtree(Config.TEMP_DIR)
            Config.TEMP_DIR.mkdir()
        logger.info("Temporary files cleaned up")
    except Exception as e:
        logger.error(f"Cleanup error: {e}")


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=Config.SERVER_HOST,
        port=Config.SERVER_PORT,
        reload=False,
        log_level="info"
    )