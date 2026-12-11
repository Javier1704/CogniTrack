import streamlit as st
import pandas as pd
import tempfile
import hashlib

from pathlib import Path

from speech import transcribe_audio
from analysis import analyse_speech
from storage import save_session, load_history
from baseline import compare_to_baseline

# 1. App config
st.set_page_config(
    page_title = "CogniTrack AI",
    page_icon = "🧠",
    layout = "wide"
)

st.title("🧠 CogniTrack AI")
st.caption("AI-assisted longitudinal speech monitoring")
st.info(
    "Research prototype only. This appication "
    "does not diagnose cognitive decline"
)

# 2. Feature labels
FEATURE_LABELS = {
    "word_per_minute": "Speech rate (WPM)",
    "vocabulary_diversity": "Vocabulary diversity",
    "pause_count": "Estimated pause count",
    "average_pause_duration": "Average pause duration (s)"
}

# 3. Reusable display functions
def display_metrics(features):
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "speech rate",
        f"{features['words_per_minute']:.1f} WPM"
    )

    col2.metric(
        "Vocabulary diversity",
        f"{features['vocabulary_diversity']:.1%}"
    )

    col3.metric(
        "Estimated pauses",
        features["pause_count"]
    )

    col4.metric(
        "Average pause",
        f"{features['average_pause_duration']:.2f} s"
    )

def display_comparison(comparison):
    st.subheader("Personal baseline comparison")

    if comparison["status"] == "collecting_baseline":

        available = comparison["sessions_available"]
        required = comparison["sessions_required"]

        st.info(
            f"{available} of {required} previous "
            "reference sessions available."
        )

        st.progress(min(available / required, 1.0))

        st.caption(
            "More independent recordings are needed "
            "before comparison becomes available."
        )

        return

    if comparison["status"] != "comparison_available":

        st.warning("Insufficient valid baseline data.")

        return

    rows = []

    for feature, values in comparison["comparisons"].items():

        change = values["percentage_change"]

        rows.append({
            "Feature": FEATURE_LABELS.get(feature, feature),
            "Baseline": values["baseline_mean"],
            "Current": values["current"],
            "Change": (
                f"{change:+.2f}%"
                if change is not None
                else "N/A"
            ),
            "Z-score": values["z_score"]
        })

    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Changes are descriptive statistics, "
        "not medical risk scores."
    )

def display_trends(history):

    if history.empty:
        st.info("No saved sessions yet.")
        return

    chart_data = history.copy().reset_index(drop=True)

    chart_data.index = chart_data.index + 1

    chart_data.index.name = "Session"

    feature = st.selectbox(
        "Select a speech characteristic",
        options=list(FEATURE_LABELS.keys()),
        format_func=lambda key: FEATURE_LABELS[key]
    )

    if feature in chart_data.columns:

        st.line_chart(chart_data[feature])

    st.subheader("Session history")

    st.dataframe(
        history,
        hide_index=True,
        use_container_width=True
    )

# 4. Navigation
page = st.sidebar.radio(
    "Navigation",
    [
        "Speech Check-in",
        "Personal Dashboard",
        "Demo Mode"
    ]
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Powered by Whisper AI and statistical "
    "baseline analysis."
)

# 5. Speech checkin page
if page == "Speech Check-in":

    st.header("Daily speech check-in")

    st.write(
        "Describe what you did yesterday. "
        "Speak naturally for approximately "
        "30 to 60 seconds."
    )

    consent = st.checkbox(
        "I agree to process my recording and "
        "save numerical features if I choose to."
    )

    audio = st.audio_input(
        "Record your voice",
        disabled=not consent
    )

    if audio is not None and consent:

        audio_bytes = audio.getvalue()

        audio_id = hashlib.sha256(
            audio_bytes
        ).hexdigest()

        # Reset displayed results for a new recording
        if st.session_state.get("audio_id") != audio_id:

            st.session_state["audio_id"] = audio_id
            st.session_state["analysis"] = None
            st.session_state["saved"] = False

        st.audio(audio_bytes, format="audio/wav")

        if st.button(
            "Analyse recording",
            type="primary",
            disabled=st.session_state.get("saved", False)
        ):

            st.session_state["analysis"] = None

            temp_path = None

            try:

                with st.spinner("Analysing speech..."):

                    # Create a temporary audio file
                    with tempfile.NamedTemporaryFile(
                        suffix=".wav",
                        delete=False
                    ) as temp_file:

                        temp_file.write(audio_bytes)
                        temp_path = Path(temp_file.name)

                    # AI transcription
                    result = transcribe_audio(temp_path)

                    # Speech feature extraction
                    features = analyse_speech(result)

                    # Compare BEFORE saving
                    history = load_history()

                    comparison = compare_to_baseline(
                        features,
                        history
                    )

                    st.session_state["analysis"] = {
                        "text": result["text"],
                        "features": features,
                        "comparison": comparison
                    }

            except Exception as error:

                st.error(f"Analysis failed: {error}")

            finally:

                # Remove temporary audio file
                if temp_path is not None:

                    temp_path.unlink(missing_ok=True)

        # Display results across Streamlit reruns
        analysis = st.session_state.get("analysis")

        if analysis is not None:

            features = analysis["features"]

            st.subheader("Speech analysis")

            display_metrics(features)

            with st.expander("View transcription"):

                st.write(analysis["text"])

            st.subheader("Recording quality")

            st.write(
                "Average word probability: "
                f"{features['average_word_probability']:.1%}"
            )

            st.write(
                "Low-probability words: "
                f"{features['low_probability_ratio']:.1%}"
            )

            st.caption(
                "Model probabilities are approximate "
                "and do not guarantee transcription accuracy."
            )

            display_comparison(
                analysis["comparison"]
            )

            st.caption(
                "Save only independent, representative "
                "recordings with accurate transcriptions."
            )

            if st.button(
                "Save session",
                disabled=st.session_state.get("saved", False)
            ):

                try:

                    save_session(features)

                    st.session_state["saved"] = True

                except Exception as error:

                    st.error(f"Saving failed: {error}")

            if st.session_state.get("saved", False):

                st.success("Session saved successfully!")

# 6.Personal dashboard
elif page == "Personal Dashboard":

    st.header("Personal speech dashboard")

    history = load_history()

    col1, col2 = st.columns(2)

    col1.metric(
        "Total sessions",
        len(history)
    )

    col2.metric(
        "Baseline collection",
        f"{min(len(history), 5)}/5"
    )

    st.progress(min(len(history) / 5, 1.0))

    display_trends(history)

# 7.Demo mode
elif page == "Demo Mode":

    st.header("Longitudinal monitoring demo")

    st.warning(
        "All data on this page is simulated. "
        "It does not represent real patient outcomes."
    )

    demo_history = pd.DataFrame({
        "words_per_minute": [
            170, 165, 172, 168, 175, 158, 151
        ],
        "vocabulary_diversity": [
            0.80, 0.78, 0.81, 0.79, 0.82, 0.76, 0.74
        ],
        "pause_count": [
            5, 4, 5, 6, 4, 7, 8
        ],
        "average_pause_duration": [
            0.60, 0.55, 0.65, 0.58, 0.62, 0.75, 0.80
        ]
    })

    current_features = {
        "words_per_minute": 140,
        "vocabulary_diversity": 0.72,
        "pause_count": 9,
        "average_pause_duration": 0.90
    }

    st.subheader("Latest simulated recording")

    display_metrics(current_features)

    comparison = compare_to_baseline(
        current_features,
        demo_history
    )

    display_comparison(comparison)

    full_history = pd.concat(
        [
            demo_history,
            pd.DataFrame([current_features])
        ],
        ignore_index=True
    )

    st.subheader("Simulated historical trends")

    display_trends(full_history)

    st.caption(
        "Simulated sessions are not saved "
        "to your personal recording history."
    )