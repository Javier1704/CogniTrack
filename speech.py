import whisper
import torch
from functools import lru_cache

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_NAME = "base"

@lru_cache(maxsize = 1)
def load_model():
    """
    Load and cache the pretrained whisper model.
    """
    print(f"Loading Whisper on {DEVICE}")

    model = whisper.load_model(
        MODEL_NAME,
        device = DEVICE
    )

    return model

def transcribe_audio(audio_path):
    """
    Transcribe audio and extract word-level timestamps.
    """
    model = load_model()

    result = model.transcribe(
        str(audio_path),
        fp16 = (DEVICE == "cuda"),
        word_timestamps = True,
        language = "en"
    )

    words = []

    for segment in result["segments"]:
        for word in segment.get("words", []):
            words.append({
                "word": word["word"].strip(),
                "start": float(word["start"]),
                "end": float(word["end"]),
                "probability": float(word["probability"])
            })

    return {
        "text": result["text"].strip(),
        "language": result["language"],
        "segments": result["segments"],
        "words": words
    }

if __name__ == "__main__":
    result = transcribe_audio("sample.m4a")

    print("\nTranscription")
    print(result["text"])

    print("\nWord timestamps:")

    for word in result["words"][:10]:
        print(word)