"""Code for Sheptooha Polish speech-to-text transcription using transformers."""

import logging
import wave
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
from huggingface_hub import snapshot_download
from pyctcdecode import BeamSearchDecoderCTC
from transformers import AutoFeatureExtractor, Wav2Vec2BertForCTC

from .const import Transcriber
from .device import is_gpu, torch_device
from .vad import has_speech

_LOGGER = logging.getLogger(__name__)
_RATE = 16000
_MIN_SECONDS = 0.25
_BEAM_WIDTH = 100


class SheptoohaTranscriber(Transcriber):
    """Wrapper for the Sheptooha Polish w2v-BERT 2.0 CTC model."""

    def __init__(
        self,
        model_id: str,
        cache_dir: Optional[Union[str, Path]] = None,
        local_files_only: bool = False,
        cpu_threads: int = 4,
        device: str = "cpu",
        vad_threshold: float = 0.5,
    ) -> None:
        """Initialize model."""
        if not is_gpu(device):
            torch.set_num_threads(cpu_threads)

        self.vad_threshold = vad_threshold
        model_path = snapshot_download(
            model_id,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(
            model_path, local_files_only=True
        )
        self.decoder = BeamSearchDecoderCTC.load_from_dir(model_path)
        self.model = Wav2Vec2BertForCTC.from_pretrained(
            model_path,
            local_files_only=True,
            dtype=torch.bfloat16 if is_gpu(device) else torch.float32,
        )
        self.model.to(torch_device(device))
        self.model.eval()

    def transcribe(
        self,
        wav_path: Union[str, Path],
        language: Optional[str],
        beam_size: int = 5,
        initial_prompt: Optional[str] = None,
    ) -> str:
        """Return transcription for a 16 kHz 16-bit mono WAV file.

        Sheptooha is Polish-only, decoding is CTC beam search with its shipped
        KenLM language model, and the model accepts no text prompt.
        """
        wav_file: wave.Wave_read = wave.open(str(wav_path), "rb")
        with wav_file:
            assert wav_file.getframerate() == _RATE, "Sample rate must be 16Khz"
            assert wav_file.getsampwidth() == 2, "Width must be 16-bit (2 bytes)"
            assert wav_file.getnchannels() == 1, "Audio must be mono"
            audio_bytes = wav_file.readframes(wav_file.getnframes())

        if len(audio_bytes) < _MIN_SECONDS * _RATE * 2:
            _LOGGER.debug(
                "Audio is shorter than %s s, skipping transcription", _MIN_SECONDS
            )
            return ""

        if not has_speech(audio_bytes, threshold=self.vad_threshold):
            _LOGGER.debug("VAD: no speech detected, skipping transcription")
            return ""

        audio = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        inputs = self.feature_extractor(
            audio, sampling_rate=_RATE, return_tensors="pt"
        )
        inputs = {
            key: (
                value.to(self.model.device, dtype=self.model.dtype)
                if value.is_floating_point()
                else value.to(self.model.device)
            )
            for key, value in inputs.items()
        }
        with torch.inference_mode():
            logits = self.model(**inputs).logits.float().cpu().numpy()[0]
        return self.decoder.decode(logits, beam_width=_BEAM_WIDTH)
