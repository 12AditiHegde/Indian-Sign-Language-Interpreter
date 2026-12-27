
from huggingface_hub import snapshot_download

# Hugging Face dataset repository
dataset_id = "vidit031/isl-isolated-40words"

# Download location
download_path = "data/raw/isl-isolated-40words"

print("Starting ISL dataset download...")

snapshot_download(
    repo_id=dataset_id,
    repo_type="dataset",
    local_dir=download_path
)

print("Dataset downloaded successfully!")
print("Saved at:", download_path)
