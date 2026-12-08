from .base import BaseASRModel
from .whisper_model import WhisperModel
from .qwen_model import QwenASRModel
from .revolab_api_model import RevolabAPIModel
from .gemini_model import GeminiModel
from .gemini_transcribe_model import GeminiTranscribeModel
from .elevenlabs_model import ElevenLabsModel
from .elevenlabs_realtime_model import ElevenLabsRealtimeModel
from .fish_audio_model import FishAudioModel
from .inworld_model import InworldModel
from .deepgram_model import DeepgramModel
from .assemblyai_model import AssemblyAIModel
from .ilmu_model import IlmuModel
from .qwen_audio_model import QwenAudioModel
from .zipformer_model import ZipformerModel

MODEL_REGISTRY: dict[str, type[BaseASRModel]] = {
    "whisper": WhisperModel,
    "qwen": QwenASRModel,
    "revolab-api": RevolabAPIModel,
    "gemini": GeminiModel,
    "gemini-transcribe": GeminiTranscribeModel,
    "elevenlabs": ElevenLabsModel,
    "elevenlabs-realtime": ElevenLabsRealtimeModel,
    "fish-audio": FishAudioModel,
    "inworld": InworldModel,
    "deepgram": DeepgramModel,
    "assemblyai": AssemblyAIModel,
    "ilmu": IlmuModel,
    "qwen-audio": QwenAudioModel,
    "zipformer": ZipformerModel,
}

__all__ = [
    "BaseASRModel",
    "WhisperModel",
    "QwenASRModel",
    "RevolabAPIModel",
    "GeminiModel",
    "GeminiTranscribeModel",
    "ElevenLabsModel",
    "ElevenLabsRealtimeModel",
    "FishAudioModel",
    "InworldModel",
    "DeepgramModel",
    "AssemblyAIModel",
    "IlmuModel",
    "QwenAudioModel",
    "ZipformerModel",
    "MODEL_REGISTRY",
]
