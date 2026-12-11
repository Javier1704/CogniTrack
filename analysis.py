import re
from statistics import mean

def analyse_speech(result, pause_threshold = 0.5):
    text = result["text"]
    timestamps = result["words"]

    if not timestamps:
        raise ValueError("No speech detected.")

    # 1. Lexical feature
    words = re.findall(
        r"\b\w+(?:['’]\w+)*\b",
        text.lower()
    )

    total_words = len(words)
    unique_words = len(set(words))

    vocabulary_diversity = (
        unique_words / total_words if total_words > 0 else 0
    )

    # 2. Temporal feature
    speech_duration = (
        timestamps[-1]["end"] - timestamps[0]["start"]
    )

    words_per_minute = (
        total_words / speech_duration * 60 if speech_duration >0 else 0
    )

    # 3. Estimated pause
    pauses = []

    for i in range(1, len(timestamps)):
        previous_end = timestamps[i - 1]["end"]
        current_start = timestamps[i]["start"]

        gap = current_start - previous_end

        if gap >= pause_threshold:
            pauses.append(gap)

    pause_count = len(pauses)

    average_pause_duration = (
        mean(pauses) if pauses else 0
    )

    total_pause_duration = sum(pauses)

    # 4. Transcription quality
    probabilities = [word["probability"] for word in timestamps]

    average_probability = mean(probabilities)

    low_probability_words = [p for p in probabilities if p < 0.7]

    low_probability_ratio = (len(low_probability_words) / len(probabilities))

    # 5. Return extracted features
    return {
        "total_words": total_words,
        "unique_words": unique_words,
        "vocabulary_diversity": round(vocabulary_diversity, 3),
        "speech_duration": round(speech_duration, 2),
        "words_per_minute": round(words_per_minute, 2),
        "pause_count": pause_count,
        "average_pause_duration": round(average_pause_duration, 2),
        "total_pause_duration": round(total_pause_duration, 2),
        "average_word_probability": round(average_probability, 3),
        "low_probability_ratio": round(low_probability_ratio, 3)
    }


def analyse_reading(reference, transcript):

    from jiwer import process_words

    def normalise(text):

        words = re.findall(
            r"\b\w+(?:['’]\w+)*\b",
            text.lower()
        )

        return " ".join(words)

    reference_clean = normalise(reference)
    transcript_clean = normalise(transcript)

    if not reference_clean:
        raise ValueError("Reference passage is empty.")

    result = process_words(
        reference_clean,
        transcript_clean
    )

    reference_count = len(reference_clean.split())

    return {
        "reference_word_count": reference_count,

        "word_error_rate": round(result.wer, 3),

        "word_match_rate": round(
            result.hits / reference_count,
            3
        ),

        "substitutions": result.substitutions,

        "omissions": result.deletions,

        "insertions": result.insertions
    }


if __name__ == "__main__":
    from speech import transcribe_audio
    result = transcribe_audio("sample.m4a")
    features = analyse_speech(result)
    print("\nExtracted speech features:\n")
    for name, value in features.items():
        print(f"{name}: {value}")