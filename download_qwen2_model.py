from pathlib import Path

try:
    from modelscope.hub.snapshot_download import snapshot_download
except ImportError as exc:
    raise SystemExit(
        "ModelScope is required. Install it with: python -m pip install modelscope"
    ) from exc


MODEL_ID = "Qwen/Qwen2-7B-Instruct"
MODEL_DIR = Path(__file__).resolve().parent / "models" / "qwen2-7b-instruct"


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {MODEL_ID} to {MODEL_DIR}")
    snapshot_download(
        model_id=MODEL_ID,
        local_dir=str(MODEL_DIR),
    )
    print("Download complete.")


if __name__ == "__main__":
    main()
