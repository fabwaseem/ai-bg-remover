"""
Background Remover API Client Example
Demonstrates how to interact with the Background Remover API server.
"""

import requests
import os
from pathlib import Path
from typing import List


class BackgroundRemoverClient:
    """Client for interacting with the Background Remover API."""

    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()

    def health_check(self) -> dict:
        """Check API health status."""
        try:
            response = self.session.get(f"{self.base_url}/health")
            response.raise_for_status()
            return response.json()
        except requests.RequestException as e:
            print(f"Health check failed: {e}")
            return {}

    def remove_background_file(self, image_path: str, output_path: str = None) -> bool:
        """Remove background from a local image file."""
        try:
            if not os.path.exists(image_path):
                print(f"File not found: {image_path}")
                return False

            with open(image_path, "rb") as f:
                files = {"file": (os.path.basename(image_path), f, "image/jpeg")}
                response = self.session.post(
                    f"{self.base_url}/remove-background", files=files
                )

            if response.status_code == 200:
                # Determine output path
                if output_path is None:
                    base_name = Path(image_path).stem
                    output_path = f"{base_name}_no_bg.png"

                # Save processed image
                with open(output_path, "wb") as f:
                    f.write(response.content)

                print(f"Background removed successfully. Saved to: {output_path}")
                return True
            else:
                print(f"API error: {response.status_code} - {response.text}")
                return False

        except Exception as e:
            print(f"Error processing file: {e}")
            return False

    def remove_background_url(self, image_url: str, output_path: str = None) -> bool:
        """Remove background from an image URL."""
        try:
            payload = {"url": image_url}
            response = self.session.post(
                f"{self.base_url}/remove-background-url", json=payload
            )

            if response.status_code == 200:
                # Determine output path
                if output_path is None:
                    output_path = f"url_image_no_bg.png"

                # Save processed image
                with open(output_path, "wb") as f:
                    f.write(response.content)

                print(
                    f"Background removed from URL successfully. Saved to: {output_path}"
                )
                return True
            else:
                print(f"API error: {response.status_code} - {response.text}")
                return False

        except Exception as e:
            print(f"Error processing URL: {e}")
            return False

    def remove_background_batch(
        self, image_paths: List[str], output_path: str = None
    ) -> bool:
        """Remove background from multiple images and get a ZIP file."""
        try:
            files = []
            for path in image_paths:
                if not os.path.exists(path):
                    print(f"Warning: File not found: {path}")
                    continue

                with open(path, "rb") as f:
                    files.append(
                        ("files", (os.path.basename(path), f.read(), "image/jpeg"))
                    )

            if not files:
                print("No valid files to process")
                return False

            response = self.session.post(
                f"{self.base_url}/remove-background-batch", files=files
            )

            if response.status_code == 200:
                # Determine output path
                if output_path is None:
                    output_path = "processed_images.zip"

                # Save ZIP file
                with open(output_path, "wb") as f:
                    f.write(response.content)

                print(f"Batch processing completed. ZIP saved to: {output_path}")
                return True
            else:
                print(f"API error: {response.status_code} - {response.text}")
                return False

        except Exception as e:
            print(f"Error in batch processing: {e}")
            return False


def main():
    """Example usage of the Background Remover API client."""

    # Initialize client
    client = BackgroundRemoverClient()

    # Check API health
    print("Checking API health...")
    health = client.health_check()
    if health:
        print(f"API Status: {health.get('status', 'unknown')}")
        print(f"Model Loaded: {health.get('model_loaded', False)}")
        print(f"Device: {health.get('device', 'unknown')}")
    else:
        print("API is not responding. Make sure the server is running.")
        return

    print("\n" + "=" * 50)

    # Example 1: Process single image file
    print("Example 1: Processing single image file")
    image_path = "sample_image.jpg"  # Replace with your image path
    if os.path.exists(image_path):
        success = client.remove_background_file(image_path)
        if success:
            print("✓ Single file processing completed")
        else:
            print("✗ Single file processing failed")
    else:
        print(f"Sample image not found: {image_path}")

    print("\n" + "=" * 50)

    # Example 2: Process image from URL
    print("Example 2: Processing image from URL")
    image_url = "https://example.com/sample-image.jpg"  # Replace with actual URL
    success = client.remove_background_url(image_url, "url_processed.png")
    if success:
        print("✓ URL processing completed")
    else:
        print("✗ URL processing failed")

    print("\n" + "=" * 50)

    # Example 3: Batch processing
    print("Example 3: Batch processing multiple images")
    batch_images = [
        "image1.jpg",
        "image2.jpg",
        "image3.jpg",
    ]  # Replace with your images
    existing_images = [img for img in batch_images if os.path.exists(img)]

    if existing_images:
        success = client.remove_background_batch(existing_images, "batch_processed.zip")
        if success:
            print("✓ Batch processing completed")
        else:
            print("✗ Batch processing failed")
    else:
        print("No sample images found for batch processing")

    print("\nAll examples completed!")


if __name__ == "__main__":
    main()
