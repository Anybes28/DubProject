"""Read our exported PCM16 WAV directly, without TorchCodec/FFmpeg DLL coupling."""
import wave

import numpy as np
import torch
from f5_tts.model.dataset import CustomDataset


class TrainingDataset(CustomDataset):
    def __getitem__(self, index):
        row = self.data[index]
        with wave.open(row['audio_path'], 'rb') as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (24000, 1, 2):
                raise ValueError('Training requires exported 24 kHz mono PCM16 WAV.')
            duration = wav.getnframes()/24000
            if not .3 <= duration <= 30:
                raise ValueError('Training sample duration must be 0.3–30 seconds.')
            audio = np.frombuffer(wav.readframes(wav.getnframes()),dtype='<i2').astype('float32')/32768
        mel = self.mel_spectrogram(torch.from_numpy(audio).unsqueeze(0)).squeeze(0)
        return {'mel_spec': mel, 'text': row['text']}
