"""Code for Cohere Transcribe transcription using HuggingFace's transformers."""

import logging
import os
import wave
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from .const import Transcriber, cohere_language
from .device import is_gpu, torch_device
from .vad import has_speech

_LOGGER = logging.getLogger(__name__)
_RATE = 16000
# Below this length the model invents text on silence and mishears most words.
_MIN_SECONDS = 0.25

# Hub kernels need a GPU and a C compiler. transformers reads this at load time.
os.environ.setdefault("USE_HUB_KERNELS", "NO")


class CohereTranscriber(Transcriber):
    """Wrapper for a Cohere Transcribe model."""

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
        self.processor = AutoProcessor.from_pretrained(
            model_id, cache_dir=cache_dir, local_files_only=local_files_only
        )

        # The weights are bfloat16, which CPUs without native support emulate.
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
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
        """Returns transcription for WAV file.

        WAV file must be 16Khz 16-bit mono audio. Decoding is greedy, so
        beam_size is ignored, and the model takes no prompt.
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

        # Per-utterance CMVN in the feature extractor scales quiet or short
        # silence up to speech-like variance, causing Nano to invent text.
        # Gate with Silero VAD without trimming clips that do contain speech.
        if not has_speech(audio_bytes, threshold=self.vad_threshold):
            _LOGGER.debug("VAD: no speech detected, skipping transcription")
            return ""

        audio = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        inputs = self.processor.apply_transcription_request(
            audio, language=cohere_language(language)
        )
        inputs = inputs.to(self.model.device, dtype=self.model.dtype)

        with torch.inference_mode():
            outputs = self.model.generate(**inputs)

        return self.processor.decode(
            outputs,
            skip_special_tokens=True,
            audio_chunk_index=inputs["audio_chunk_index"],
        )[0]
