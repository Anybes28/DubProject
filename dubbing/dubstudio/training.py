"""Launch an explicitly configured local F5 PyTorch trainer with a readable log."""
import json
import math
import os
from pathlib import Path
import subprocess
import time

from .media import HIDDEN, check_cancel

ROOT = Path(__file__).resolve().parents[2]


def validate_training_job(job):
    for field in ("python", "checkpoint", "vocab"):
        if not Path(job.get(field, "")).is_file():
            raise ValueError(f"Не найден файл: {field}.")
    if Path(job["checkpoint"]).suffix.lower() not in (".pt", ".safetensors"):
        raise ValueError("Для обучения нужен исходный .pt/.safetensors. Vulkan .tmod служит для синтеза.")
    if not (Path(job["dataset"])/"manifest.json").is_file():
        raise ValueError("Сначала экспортируйте проверенный датасет персонажа.")
    if job.get("architecture") not in ("F5TTS_Base", "F5TTS_v1_Base"):
        raise ValueError("Выберите архитектуру, соответствующую исходному checkpoint.")
    if not 1 <= int(job.get("epochs", 0)) <= 10000:
        raise ValueError("Число эпох: 1–10000.")
    rate = float(job.get("learning_rate", 0))
    if not math.isfinite(rate) or not 0 < rate <= .001:
        raise ValueError("Learning rate должен быть больше нуля и не выше 0.001.")


def run_training(job, cancel, progress):
    validate_training_job(job)
    output = Path(job["output"]).resolve()
    if output.exists():
        raise ValueError("Выберите новую папку обучения. Предыдущий запуск останется сохранённым.")
    output.mkdir(parents=True)
    job = {**job, "output": str(output)}
    request = output/"training-job.json"
    request.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "WANDB_MODE": "disabled"}
    log_path = output/"training.log"
    with log_path.open("w+b") as log:
        process = subprocess.Popen([job["python"], "-X", "utf8", "-u", str(ROOT/"dubbing/training/train_f5.py"), str(request)],
                                   stdout=log, stderr=log, env=env, **HIDDEN)
        try:
            while process.poll() is None:
                check_cancel(cancel)
                progress(0, f"Дообучение в отдельном процессе · журнал: {log_path}")
                cancel.wait(.5)
            if process.returncode:
                log.seek(0, os.SEEK_END)
                log.seek(max(0, log.tell()-4000))
                raise RuntimeError(log.read().decode("utf-8", errors="replace")[-4000:])
        except BaseException:
            if process.poll() is None:
                if HIDDEN:
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, **HIDDEN)
                else:
                    process.kill()
                process.wait()
            raise
    progress(1, f"Дообучение завершено: {output}")
    return output
