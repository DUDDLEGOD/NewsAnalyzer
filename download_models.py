# download_models.py
from transformers import TrOCRProcessor, VisionEncoderDecoderModel, pipeline


def download():
    print("Downloading OCR model (microsoft/trocr-base-printed)...")
    TrOCRProcessor.from_pretrained("microsoft/trocr-base-printed")
    VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-printed")
    print("OCR model downloaded.")

    print("\nDownloading summarization model (facebook/bart-large-cnn)...")
    pipeline("summarization", model="facebook/bart-large-cnn")
    print("Summarization model downloaded.")

    print("\nAll models have been downloaded and cached locally.")


if __name__ == "__main__":
    download()
