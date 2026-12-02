"""Optional real fine-tuning. Execute in a separately installed official F5/PyTorch env.

No downloads, no alteration of the Vulkan model or the old Overvoice project.
API references: SWivid/F5-TTS model.Trainer, CustomDatasetPath, custom tokenizer.
"""
import json
import os
from pathlib import Path
import shutil
import socket
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["WANDB_MODE"] = "disabled"


def main():
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    def offline(*args, **kwargs):
        raise RuntimeError("Network disabled: training requires local files.")
    socket.socket.connect = offline
    try:
        from datasets import Dataset
        from f5_tts.model import CFM, DiT, Trainer
        from dubstudio.training_data import TrainingDataset
        from f5_tts.model.utils import get_tokenizer
        import torch
    except ImportError as error:
        raise RuntimeError("Выбранный Python не содержит официальный f5-tts и PyTorch. "
                           "Настройте отдельное окружение обучения; окружение Vox для синтеза не подходит.") from error
    output = Path(job["output"])
    torch.set_num_threads(8)
    manifest = json.loads((Path(job["dataset"])/"manifest.json").read_text(encoding="utf-8"))
    rows = [{"audio_path": item["audio_path"], "text": item["text"], "duration": item["duration"]}
            for item in manifest["samples"]]
    if not rows:
        raise ValueError("В датасете нет образцов.")
    vocab, size = get_tokenizer(job["vocab"], "custom")
    unknown = set("".join(row["text"] for row in rows))-set(vocab)
    if unknown:
        raise ValueError(f"Символы отсутствуют в словаре checkpoint: {sorted(unknown)}")
    prepared = output/"prepared"
    prepared.mkdir()
    Dataset.from_list(rows).save_to_disk(str(prepared/"raw"))
    (prepared/"duration.json").write_text(json.dumps({"duration": [r["duration"] for r in rows]}), encoding="utf-8")
    model_config = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4)
    if job["architecture"] == "F5TTS_Base":
        model_config.update(text_mask_padding=False, pe_attn_head=1)
    model_config.update(job.get("model_config", {}))
    mel = dict(target_sample_rate=24000, n_mel_channels=100, hop_length=256, win_length=1024, n_fft=1024, mel_spec_type="vocos")
    model = CFM(transformer=DiT(**model_config, text_num_embeds=size, mel_dim=100),
                vocab_char_map=vocab, mel_spec_kwargs=mel)
    checkpoints = output/"checkpoints"
    checkpoints.mkdir()
    initial = Path(job["checkpoint"])
    shutil.copy2(initial, checkpoints/("pretrained_"+initial.name))
    total_updates = len(rows)*int(job["epochs"])
    trainer = Trainer(model, int(job["epochs"]), float(job["learning_rate"]),
        num_warmup_updates=min(20, max(1, total_updates//10)) if total_updates > 1 else 0,
        save_per_updates=50, last_per_updates=25,
        keep_last_n_checkpoints=2, checkpoint_path=str(checkpoints), batch_size_per_gpu=1,
        batch_size_type="sample", max_samples=1, logger=None, log_samples=False,
        accelerate_kwargs={"cpu": job.get("device", "cpu") == "cpu"})
    dataset = TrainingDataset(rows, durations=[r['duration'] for r in rows], **mel)
    print(f"Training {manifest['speaker']}: {len(rows)} samples. Device: {trainer.accelerator.device}", flush=True)
    trainer.train(dataset, num_workers=1, resumable_with_seed=42)
    print("TRAINING COMPLETE. Checkpoints require a separate validated conversion before Vulkan inference.", flush=True)


if __name__ == "__main__":
    main()
