import pandas as pd
import math

MIN_BASELINE_SESSIONS = 5

# Features used for longitudinal monitoring
MONITORED_FEATURES = {

    "free_speech": [
        "words_per_minute",
        "vocabulary_diversity",
        "pause_count",
        "average_pause_duration"
    ],

    "guided_reading": [
        "words_per_minute",
        "pause_count",
        "average_pause_duration",
        "word_error_rate",
        "word_match_rate"
    ]
}

def compare_to_baseline(current_features, history, task_type = "free_speech"):
    if len(history) < MIN_BASELINE_SESSIONS:
        return {
            "status": "collecting_baseline",
            "sessions_available": len(history),
            "sessions_required": MIN_BASELINE_SESSIONS,
            "comparsions": {}
        }

    baseline = history.head(MIN_BASELINE_SESSIONS)

    comparisons = {}

    selected_features = MONITORED_FEATURES[task_type]

    for feature in selected_features:
        if feature not in baseline.columns:
            continue

        if feature not in current_features:
            continue

        values = pd.to_numeric(
            baseline[feature],
            errors = "coerce"
        ).dropna()

        if len(values) < MIN_BASELINE_SESSIONS:
            continue

        current_value = float(current_features[feature])

        if not math.isfinite(current_value):
            continue

        # Baseline statistics
        baseline_mean = float(values.mean())
        baseline_std = float(values.std(ddof = 1))

        difference = current_value - baseline_mean

        # Percentage change
        percentage_change = (
            difference / baseline_mean * 100 if baseline_mean != 0 else None
        )

        # Z-score
        z_score = (difference / baseline_std if baseline_std > 1e-8 else None)

        comparisons[feature] = {
            "current": round(current_value, 3),
            "baseline_mean": round(baseline_mean, 3),
            "baseline_std": round(baseline_std, 3),
            "difference": round(difference, 3),
            "percentage_change": (round(percentage_change, 2) if percentage_change is not None else None),
            "z_score": (round(z_score, 2) if z_score is not None else None)
        }

    return {
        "status": ("comparison_available" if comparisons else "insufficient_valid_data"),
        "sessions_available": len(history),
        "baseline_sessions": len(baseline),
        "comparisons": comparisons
    }


if __name__ == "__main__":

    from pprint import pprint

    # Simulated reference sessions
    simulated_history = pd.DataFrame({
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

    # Simulated new recording
    current_features = {
        "words_per_minute": 140,
        "vocabulary_diversity": 0.72,
        "pause_count": 9,
        "average_pause_duration": 0.90
    }

    results = compare_to_baseline(
        current_features,
        simulated_history
    )

    print("\nSimulated baseline comparison:\n")

    pprint(results)
