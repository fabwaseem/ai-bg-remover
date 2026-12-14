# Background Remover API

A high-performance REST API server for removing backgrounds from images using the RMBG-2.0 model. Built with FastAPI, following OOP principles and best practices.

## Features

- **Single Image Processing**: Remove background from individual images
- **URL Processing**: Process images directly from URLs
- **Batch Processing**: Handle multiple images at once with ZIP output
- **Async Processing**: Non-blocking operations for better performance
- **GPU Support**: Automatic GPU detection and utilization
- **Error Handling**: Comprehensive error handling and logging
- **Docker Support**: Easy deployment with Docker
- **API Documentation**: Auto-generated OpenAPI/Swagger docs

## Requirements

- Python 3.8+
- CUDA-compatible GPU (optional, CPU fallback available)
- 4GB+ RAM recommended
- 2GB+ storage for model files

## Installation

### Method 1: Direct Python Installation

1. **Clone or create the project directory:**
```bash
mkdir bg-remover-api
cd bg-remover-api
```

2. **Create virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Run the server:**
```bash
python main.py
```

### Method 2: Docker Installation

1. **Build the Docker image:**
```bash
docker build -t bg-remover-api .
```

2. **Run the container:**
```bash
docker run -p 8000:8000 bg-remover-api
```

For GPU support:
```bash
docker run --gpus all -p 8000:8000 bg-remover-api
```

## API Endpoints

### Health Check
```http
GET /health
```
Returns server status and model information.

### Single Image Processing
```http
POST /remove-background
Content-Type: multipart/form-data
```
Upload an image file and get the processed image with background removed.

**Parameters:**
- `file`: Image file (JPEG, PNG, BMP, TIFF, WebP)

### URL Image Processing
```http
POST /remove-background-url
Content-Type: application/json
```
Process an image from a URL.

**Body:**
```json
{
  "url": "https://example.com/image.jpg"
}
```

### Batch Processing
```http
POST /remove-background-batch
Content-Type: multipart/form-data
```
Process multiple images and receive a ZIP file with all processed images.

**Parameters:**
- `files`: Multiple image files (max 10 files)

## Usage Examples

### Using cURL

**Single image:**
```bash
curl -X POST "http://localhost:8000/remove-background" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@image.jpg" \
  --output processed_image.png
```

**URL image:**
```bash
curl -X POST "http://localhost:8000/remove-background-url" \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com/image.jpg"}' \
  --output processed_image.png
```

**Batch processing:**
```bash
curl -X POST "http://localhost:8000/remove-background-batch" \
  -H "Content-Type: multipart/form-data" \
  -F "files=@image1.jpg" \
  -F "files=@image2.jpg" \
  -F "files=@image3.jpg" \
  --output processed_images.zip
```

### Using Python Client

See `client_example.py` for a complete Python client implementation.

```python
from client_example import BackgroundRemoverClient

client = BackgroundRemoverClient()

# Process single image
client.remove_background_file("input.jpg", "output.png")

# Process from URL
client.remove_background_url("https://example.com/image.jpg", "output.png")

# Batch process
client.remove_background_batch(["img1.jpg", "img2.jpg"], "batch.zip")
```

## Configuration

The API server can be configured through environment variables or by modifying the `Config` class in `main.py`:

- `SERVER_HOST`: Server host (default: "0.0.0.0")
- `SERVER_PORT`: Server port (default: 8000)
- `MAX_IMAGE_SIZE`: Maximum image size in bytes (default: 10MB)
- `MAX_BATCH_SIZE`: Maximum number of images in batch (default: 10)

## API Documentation

Once the server is running, visit:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## Performance Tips

1. **GPU Usage**: The API automatically uses GPU if available. Ensure CUDA is properly installed.
2. **Batch Processing**: Use batch endpoints for multiple images to improve throughput.
3. **Image Size**: Smaller images process faster. Consider resizing large images.
4. **Concurrent Requests**: The server handles concurrent requests efficiently.

## Error Handling

The API provides detailed error messages for common issues:

- **400 Bad Request**: Invalid input (unsupported format, file too large, etc.)
- **500 Internal Server Error**: Processing errors (model issues, memory problems, etc.)

All errors include descriptive messages to help with debugging.

## Logging

The server logs important events:
- Model loading status
- Processing errors
- Performance metrics

Logs are written to stdout and can be redirected to files if needed.

## Security Considerations

- **File Size Limits**: Enforced to prevent DoS attacks
- **File Type Validation**: Only allowed image formats are processed
- **URL Validation**: URLs are validated before processing
- **CORS**: Configured for cross-origin requests (adjust as needed)

## Troubleshooting

### Common Issues

1. **Model loading fails:**
   - Check internet connection (model downloads on first run)
   - Verify sufficient disk space (2GB+ needed)
   - Check Hugging Face transformers installation

2. **GPU not detected:**
   - Verify CUDA installation
   - Check GPU memory availability
   - The API will fallback to CPU automatically

3. **Out of memory errors:**
   - Reduce image size
   - Process fewer images in batch
   - Use CPU instead of GPU for large images

4. **Slow processing:**
   - Use GPU if available
   - Process images in batches
   - Resize large images before processing

### Debug Mode

Run with debug logging:
```bash
python -c "import logging; logging.basicConfig(level=logging.DEBUG); exec(open('main.py').read())"
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## License

This project is licensed under the MIT License. See LICENSE file for details.

## Model

Background removal uses the [RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0) model from BRIA AI. The model weights have their own license (non-commercial unless you have a commercial agreement with BRIA), separate from this project's MIT license. Check it before using the service commercially.

Built by [Waseem Anjum](https://fabwaseem.com).
