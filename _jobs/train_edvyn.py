"""Launch Edvyn SDXL LoRA training (kohya sd-scripts, AdamW, sdpa, no xformers)."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
TRAIN = ROOT / "_training"
SD = TRAIN / "sd-scripts" / "sdxl_train_network.py"
PY = TRAIN / "Scripts" / "python.exe"
DATA = ROOT / "dataset" / "edvyn_lora"
CKPT = Path(r"C:\Users\aayus\AppData\Local\Comfy-Desktop\ComfyUI-Shared\models\checkpoints\Illustrious-XL-v2.0.safetensors")
OUT = Path(r"C:\Users\aayus\AppData\Local\Comfy-Desktop\ComfyUI-Shared\models\loras")


def refresh_training_data(data=DATA):
    images = sorted(data.glob("edvyn_*.png"))
    if not images:
        raise ValueError("No Edvyn images found; keeping the existing training data")
    sources = []
    for image in images:
        caption = image.with_suffix(".txt")
        if not caption.is_file():
            raise ValueError(f"Missing caption: {caption}")
        sources.extend((image, caption))
    rep = data / "10_edvyn"
    rep.mkdir(exist_ok=True)
    for source in sources:
        target = rep / source.name
        if target.is_symlink():
            if source.suffix == ".png" and target.resolve() == source.resolve():
                continue
            target.unlink()
        if source.suffix == ".png" and not target.exists():
            try:
                target.symlink_to(source.resolve())
                continue
            except OSError:
                pass
        shutil.copy2(source, target)
    names = {source.name for source in sources}
    for pattern in ("edvyn_*.png", "edvyn_*.txt"):
        for target in rep.glob(pattern):
            if target.name not in names:
                target.unlink()
    return rep

cmd = [str(PY), str(SD),
       "--pretrained_model_name_or_path", str(CKPT),
       "--train_data_dir", str(DATA),
       "--resolution", "1024,1024",
       "--train_batch_size", "1",
       "--max_train_epochs", "10",
       "--network_module", "networks.lora",
       "--network_dim", "16", "--network_alpha", "8",
       "--optimizer_type", "AdamW",
       "--learning_rate", "1e-4", "--unet_lr", "1e-4", "--text_encoder_lr", "5e-5",
       "--lr_scheduler", "cosine", "--lr_warmup_steps", "150",
       "--mixed_precision", "bf16", "--save_precision", "fp16",
       "--save_model_as", "safetensors",
       "--cache_latents",
       "--clip_skip", "2",
       "--sdpa",
       "--output_dir", str(OUT), "--output_name", "edvyn_crael",
       "--save_every_n_epochs", "5",
       "--caption_extension", ".txt"]
def main():
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    refresh_training_data()
    print("CMD:", " ".join(cmd), flush=True)
    result = subprocess.run(cmd, cwd=str(TRAIN / "sd-scripts"))
    print(f"TRAIN_EXIT {result.returncode}", flush=True)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
