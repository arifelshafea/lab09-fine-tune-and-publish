"""Publish the trained model and Gradio Space to Hugging Face."""

from pathlib import Path

from huggingface_hub import HfApi

# Define the Hugging Face repository addresses.
USERNAME = "ariffatah"
MODEL_ID = f"{USERNAME}/lakeshore-ticket-sorter-model"
SPACE_ID = f"{USERNAME}/lakeshore-ticket-sorter"

# Define the local directories.
MODEL_DIR = Path("model")
SPACE_DIR = Path("space")

# Define the files required for publishing.
MODEL_FILES = [
    "README.md",
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
]

SPACE_FILES = [
    "app.py",
    "requirements.txt",
    "README.md",
]


# Verify that all required files exist before publishing.
def validate_files(directory, required_files):
    for filename in required_files:
        path = directory / filename

        if not path.is_file():
            raise FileNotFoundError(f"Required publishing file not found: {path}")

        if path.stat().st_size == 0:
            raise ValueError(f"Required file is empty: {path}")

        print(f"PASS: {path}")


# Create and upload the public model repository.
def publish_model(api):
    api.create_repo(
        repo_id=MODEL_ID,
        repo_type="model",
        private=False,
        exist_ok=True,
    )

    api.upload_folder(
        folder_path=str(MODEL_DIR),
        repo_id=MODEL_ID,
        repo_type="model",
        allow_patterns=MODEL_FILES + ["LICENSE", "NOTICE"],
        commit_message="Publish fine-tuned Lakeshore ticket classifier",
    )

    print("\nModel published successfully:")
    print(f"https://huggingface.co/{MODEL_ID}")


# Create and upload the public Gradio Space.
def publish_space(api):
    api.create_repo(
        repo_id=SPACE_ID,
        repo_type="space",
        space_sdk="gradio",
        private=False,
        exist_ok=True,
    )

    api.upload_folder(
        folder_path=str(SPACE_DIR),
        repo_id=SPACE_ID,
        repo_type="space",
        allow_patterns=SPACE_FILES,
        commit_message="Deploy Lakeshore Ticket Sorter Gradio app",
    )

    print("\nSpace files published successfully:")
    print(f"https://huggingface.co/spaces/{SPACE_ID}")


# Run the complete publishing workflow.
def main():
    print("=" * 60)
    print("VERIFYING PUBLISHING FILES")
    print("=" * 60)

    validate_files(MODEL_DIR, MODEL_FILES)
    validate_files(SPACE_DIR, SPACE_FILES)

    # Use the authentication token saved by the Hugging Face CLI.
    api = HfApi()

    # Verify that the correct Hugging Face account is authenticated.
    account = api.whoami()

    if account["name"] != USERNAME:
        raise ValueError(f"Please sign in to the Hugging Face account: {USERNAME}")

    print("\nAuthenticated account:", account["name"])

    # Publish the trained model before deploying the application.
    print("\nPublishing model...")
    publish_model(api)

    # Publish the application after the model is available.
    print("\nPublishing Space...")
    publish_space(api)

    print("\nSUCCESS: Publishing completed!")
    print("Model:", f"https://huggingface.co/{MODEL_ID}")
    print("Space:", f"https://huggingface.co/spaces/{SPACE_ID}")


# Execute publishing only when this script is run directly.
if __name__ == "__main__":
    main()
