
import json

from llm import generate_text


def generate_insights(features, comparison):

    if comparison["status"] != "comparison_available":

        return (
            "Your recording has been analysed. "
            "More comparable recordings are needed "
            "to establish your personal reference baseline."
        )

    data = {
        "current_features": features,
        "baseline_comparison": comparison
    }

    data_json = json.dumps(
        data,
        indent=2
    )

    prompt = f"""
    You are a speech measurement explanation assistant
    for a non-clinical research prototype.

    Explain the supplied numerical measurements in
    simple English suitable for an older adult.

    Rules:
    - Use only the supplied measurements.
    - Do not invent information or statistics.
    - Do not calculate new medical scores.
    - Do not diagnose any medical condition.
    - Do not infer cognitive decline or dementia.
    - Do not describe changes as healthy or unhealthy.
    - Do not claim that cognitive function has improved.
    - Explain that speech measurements can vary due
      to fatigue, stress, task difficulty, recording
      quality and transcription errors.
    - Recommend comparable future recordings.
    - Keep the response below 120 words.

    Use three short sections:

    1. Speech observations
    2. Possible influences
    3. Next steps

    Measurement data:
    {data_json}
    """

    return generate_text(
        prompt,
        temperature=0.2
    )


if __name__ == "__main__":

    import pandas as pd

    from baseline import compare_to_baseline

    history = pd.DataFrame({
        "words_per_minute": [
            170, 165, 172, 168, 175
        ],
        "vocabulary_diversity": [
            0.80, 0.78, 0.81, 0.79, 0.82
        ],
        "pause_count": [
            5, 4, 5, 6, 4
        ],
        "average_pause_duration": [
            0.60, 0.55, 0.65, 0.58, 0.62
        ]
    })

    current_features = {
        "words_per_minute": 140,
        "vocabulary_diversity": 0.72,
        "pause_count": 9,
        "average_pause_duration": 0.90
    }

    comparison = compare_to_baseline(
        current_features,
        history
    )

    print("\nAI-generated speech insights:\n")

    print(
        generate_insights(
            current_features,
            comparison
        )
    )
