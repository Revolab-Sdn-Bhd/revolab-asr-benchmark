"""Zipformer transducer runner via sherpa-onnx (CPU, no k2 build required)."""

from __future__ import annotations

import os
import time

import numpy as np

from .base import BaseASRModel, TranscriptionResult

# Registered Hugging Face checkpoints: logical name → repo + file names.
# Files are fetched with hf_hub_download (respects HF_TOKEN / `hf auth login`).
CHECKPOINT_MAP: dict[str, dict[str, str]] = {
    # Scicom Tiny Malaysian STT, transducer head, v6 (the repo root).
    # 41.7M parameters, int8 ONNX. https://huggingface.co/Scicom-intl/Tiny-Malaysian-STT-Transducer
    "scicom-tiny-malaysian-stt-transducer": {
        "repo_id": "Scicom-intl/Tiny-Malaysian-STT-Transducer",
        "encoder": "encoder.int8.onnx",
        "decoder": "decoder.int8.onnx",
        "joiner":  "joiner.int8.onnx",
        "tokens":  "tokens.txt",
    },
}

_FILE_KEYS = ("encoder", "decoder", "joiner", "tokens")


class ZipformerModel(BaseASRModel):
    """
    Offline (whole-clip) Zipformer transducer through sherpa-onnx.

    model_id:
      - a key of CHECKPOINT_MAP, downloaded from Hugging Face, or
      - a local directory holding encoder.onnx, decoder.onnx, joiner.onnx and tokens.txt

    kwargs: num_threads (default 4), decoding_method (default "greedy_search").

    Install: pip install -r requirements/zipformer.txt
    """

    def _load_model(self) -> None:
        try:
            import sherpa_onnx
        except ImportError as e:
            raise ImportError(
                "sherpa-onnx is required for ZipformerModel. "
                "Install via: pip install -r requirements/zipformer.txt"
            ) from e

        if self.model_id in CHECKPOINT_MAP:
            paths = self._download_checkpoint(self.model_id)
        elif os.path.isdir(self.model_id):
            paths = {k: os.path.join(self.model_id, f"{k}.onnx") for k in _FILE_KEYS[:3]}
            paths["tokens"] = os.path.join(self.model_id, "tokens.txt")
        else:
            raise ValueError(
                f"Unknown model_id '{self.model_id}'. "
                f"Use one of {list(CHECKPOINT_MAP)} or a local directory."
            )

        self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=paths["encoder"],
            decoder=paths["decoder"],
            joiner=paths["joiner"],
            tokens=paths["tokens"],
            num_threads=self.kwargs.get("num_threads", 4),
            sample_rate=16000,
            feature_dim=80,
            decoding_method=self.kwargs.get("decoding_method", "greedy_search"),
        )

    @staticmethod
    def _download_checkpoint(name: str) -> dict[str, str]:
        from huggingface_hub import hf_hub_download

        info = CHECKPOINT_MAP[name]
        return {k: hf_hub_download(repo_id=info["repo_id"], filename=info[k]) for k in _FILE_KEYS}

    def transcribe_batch(
        self,
        audio_arrays: list[np.ndarray],
        sample_rates: list[int],
        audio_lengths_s: list[float],
    ) -> list[TranscriptionResult]:
        results = []
        for audio, sr, dur in zip(audio_arrays, sample_rates, audio_lengths_s):
            if sr != 16000:
                audio = self._resample(audio, sr, 16000)
            audio = audio.astype(np.float32)

            t0 = time.perf_counter()
            stream = self._recognizer.create_stream()
            stream.accept_waveform(sample_rate=16000, waveform=audio)
            self._recognizer.decode_stream(stream)
            prediction = stream.result.text.strip()
            elapsed = time.perf_counter() - t0

            results.append(TranscriptionResult(
                prediction=prediction,
                audio_length_s=dur,
                transcription_time_s=elapsed,
            ))
        return results

    @staticmethod
    def _resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        try:
            import resampy
            return resampy.resample(audio, orig_sr, target_sr)
        except ImportError:
            n = int(len(audio) * target_sr / orig_sr)
            return np.interp(
                np.linspace(0, len(audio) - 1, n),
                np.arange(len(audio)),
                audio,
            ).astype(np.float32)
