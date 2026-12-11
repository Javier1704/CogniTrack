
import streamlit as st
import pandas as pd
import tempfile
import hashlib
import wave
import io

from pathlib import Path

from speech import transcribe_audio
from analysis import analyse_speech, analyse_reading
from storage import save_session, load_history
from baseline import compare_to_baseline
from passages import get_passage
from insights import generate_insights


# ==========================================
# 1. APPLICATION CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="CogniTrack AI",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 CogniTrack AI")

st.caption(
    "Speech. Patterns. Awareness."
)

st.info(
    "AI-assisted speech change monitoring prototype. "
    "Not a medical assessment or diagnostic tool."
)


# ==========================================
# 2. CONFIGURATION
# ==========================================

MIN_BASELINE_SESSIONS = 5

FEATURE_LABELS = {
    "words_per_minute": "Speech rate (WPM)",
    "vocabulary_diversity": "Vocabulary diversity",
    "pause_count": "Estimated pause count",
    "average_pause_duration": "Average pause duration (s)",
    "word_error_rate": "Transcript word error rate",
    "word_match_rate": "Reference word match rate"
}

TASK_FEATURES = {
    "free_speech": [
        "words_per_minute",
        "vocabulary_diversity",
        "pause_count",
        "average_pause_duration"
    ],

    "guided_reading": [
        "words_per_minute",
        "word_match_rate",
        "word_error_rate",
        "pause_count",
        "average_pause_duration"
    ]
}


# ==========================================
# 3. DISPLAY FUNCTIONS
# ==========================================

def display_metrics(features, task_type):

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Speech rate",
        f"{features['words_per_minute']:.1f} WPM"
    )

    if task_type == "guided_reading":

        col2.metric(
            "Reference word match",
            f"{features['word_match_rate']:.1%}"
        )

    else:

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

    if task_type == "guided_reading":

        st.subheader("Reference text comparison")

        a, b, c, d = st.columns(4)

        a.metric(
            "Word error rate",
            f"{features['word_error_rate']:.1%}"
        )

        b.metric(
            "Substitutions",
            features.get("substitutions", "N/A")
        )

        c.metric(
            "Omissions",
            features.get("omissions", "N/A")
        )

        d.metric(
            "Insertions",
            features.get("insertions", "N/A")
        )

        st.caption(
            "Transcript mismatches may result from "
            "speech recognition errors and are not "
            "confirmed reading or cognitive errors."
        )


def display_comparison(comparison):

    st.subheader("Personal baseline comparison")

    if comparison["status"] == "collecting_baseline":

        available = comparison["sessions_available"]
        required = comparison["sessions_required"]

        st.progress(min(available / required, 1.0))

        st.info(
            f"{available} of {required} previous "
            "reference sessions available."
        )

        return

    if comparison["status"] != "comparison_available":

        st.warning("Insufficient valid baseline data.")
        return

    rows = []

    for feature, values in comparison["comparisons"].items():

        change = values["percentage_change"]

        rows.append({
            "Feature": FEATURE_LABELS.get(
                feature, feature
            ),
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
        "Statistical differences are not "
        "medical risk scores."
    )


# ==========================================
# 4. RECORDING QUALITY
# ==========================================

def check_recording_quality(features, audio_duration):

    warnings = []

    if audio_duration < 15:
        warnings.append(
            "The recording is shorter than 15 seconds."
        )

    if features["total_words"] < 25:
        warnings.append(
            "Too few recognised words for "
            "a useful comparison."
        )

    if features["low_probability_ratio"] > 0.20:
        warnings.append(
            "A substantial proportion of words "
            "have low transcription probabilities."
        )

    if features["average_word_probability"] < 0.75:
        warnings.append(
            "Average transcription probability is low."
        )

    return warnings


# ==========================================
# 5. FALLBACK INSIGHTS
# ==========================================

def fallback_insights(comparison):

    if comparison["status"] != "comparison_available":

        return (
            "More comparable recordings are needed "
            "to establish your reference baseline."
        )

    observations = []

    for feature, values in comparison["comparisons"].items():

        label = FEATURE_LABELS.get(feature, feature)

        observations.append(
            f"- {label}: {values['current']} "
            f"compared with a reference average "
            f"of {values['baseline_mean']}."
        )

    return (
        "### Speech observations\n\n"
        + "\n".join(observations)
        + "\n\n### Possible influences\n\n"
        "Recording conditions, fatigue, stress, "
        "task familiarity and transcription errors "
        "may influence these measurements."
        "\n\n### Next steps\n\n"
        "Continue collecting comparable recordings. "
        "These observations do not establish "
        "cognitive decline."
    )


def display_ai_insights(features, comparison, key):

    st.subheader("Personal speech insights")

    if comparison["status"] != "comparison_available":

        st.info(fallback_insights(comparison))
        return

    if st.button(
        "Generate AI insights",
        key=f"generate_{key}"
    ):

        with st.spinner("Generating observations..."):

            try:

                # Provide only task-specific measurements
                safe_features = {
                    feature: features[feature]
                    for feature in comparison["comparisons"]
                    if feature in features
                }

                text = generate_insights(
                    safe_features,
                    comparison
                )

                if not text or not text.strip():
                    raise ValueError("Empty AI response")

                st.session_state[f"insights_{key}"] = {
                    "text": text,
                    "source": "AI-generated"
                }

            except Exception:

                st.session_state[f"insights_{key}"] = {
                    "text": fallback_insights(comparison),
                    "source": "Statistical fallback"
                }

    insight = st.session_state.get(f"insights_{key}")

    if insight:

        st.caption(insight["source"])

        st.markdown(insight["text"])

        st.caption(
            "AI explanations may contain errors. "
            "Refer to the numerical measurements "
            "above for the underlying results."
        )


# ==========================================
# 6. HISTORICAL CHARTS
# ==========================================

def display_trends(history, task_type, key):

    if history.empty:

        st.info("No saved sessions yet.")
        return

    available_features = [
        feature
        for feature in TASK_FEATURES[task_type]
        if feature in history.columns
    ]

    if not available_features:
        st.info("No compatible measurements.")
        return

    feature = st.selectbox(
        "Select a characteristic to visualise",
        available_features,
        format_func=lambda x: FEATURE_LABELS[x],
        key=f"chart_{key}"
    )

    chart_data = history.copy().reset_index(drop=True)

    chart_data.index += 1
    chart_data.index.name = "Session"

    values = pd.to_numeric(
        chart_data[feature],
        errors="coerce"
    )

    chart = pd.DataFrame({
        "Measurement": values
    })

    # Add reference mean when available
    if len(values) >= MIN_BASELINE_SESSIONS:

        reference = values.head(MIN_BASELINE_SESSIONS)

        if reference.notna().all():

            chart["Reference mean"] = reference.mean()

    st.line_chart(chart)

    st.subheader("Historical sessions")

    st.dataframe(
        history,
        hide_index=True,
        use_container_width=True
    )


# ==========================================
# 7. SIDEBAR NAVIGATION
# ==========================================

page = st.sidebar.radio(
    "Navigation",
    [
        "Speech Check-in",
        "Personal Dashboard",
        "Demo Mode"
    ]
)

st.sidebar.divider()

st.sidebar.markdown(
    "**AI models**\n\n"
    "- Whisper — speech recognition\n"
    "- Qwen — generative AI via Ollama"
)

st.sidebar.caption(
    "Local AI processing and personalised "
    "statistical reference monitoring."
)


# ==========================================
# 8. SPEECH CHECK-IN
# ==========================================

if page == "Speech Check-in":

    st.header("Daily speech check-in")

    task = st.radio(
        "Choose your assessment mode",
        ["Guided reading", "Free speech"],
        horizontal=True
    )

    task_type = (
        "guided_reading"
        if task == "Guided reading"
        else "free_speech"
    )

    passage_id = ""
    reference_text = ""

    if task_type == "guided_reading":

        st.subheader("Your reading passage")

        with st.spinner("Retrieving reading passage..."):

            try:

                passage = get_passage()

                passage_id = passage["passage_id"]
                reference_text = passage["text"]

            except Exception as error:

                st.error(f"Unable to load passage: {error}")
                st.stop()

        source = passage.get("source", "unknown")

        source_labels = {
            "ai_generated": "AI-generated reference passage",
            "predefined_fallback": "Predefined reference passage",
            "unknown": "Saved reference passage"
        }

        st.caption(source_labels.get(source, source))

        with st.container(border=True):

            st.markdown(
                f"### {reference_text}"
            )

        st.write(
            "Read the entire passage aloud "
            "at your natural pace."
        )

    else:

        st.subheader("Your speaking prompt")

        st.write(
            "Describe what you did yesterday. "
            "Speak naturally for 30–60 seconds."
        )

    consent = st.checkbox(
        "I agree to process my recording "
        "and optionally save numerical features."
    )

    audio = st.audio_input(
        "Record your voice",
        disabled=not consent,
        key=f"audio_{task_type}_{passage_id}"
    )

    if audio is not None and consent:

        audio_bytes = audio.getvalue()

        # Include task and passage in recording identity
        identity = (
            task_type.encode()
            + passage_id.encode()
            + audio_bytes
        )

        audio_id = hashlib.sha256(identity).hexdigest()

        if st.session_state.get("audio_id") != audio_id:

            st.session_state["audio_id"] = audio_id
            st.session_state["analysis"] = None

        saved_ids = st.session_state.setdefault(
            "saved_audio_ids", set()
        )

        st.audio(audio_bytes, format="audio/wav")

        if st.button(
            "Analyse recording",
            type="primary"
        ):

            temp_path = None

            st.session_state["analysis"] = None

            st.session_state.pop(
                f"insights_{audio_id}", None
            )

            try:

                with st.spinner("Analysing your speech..."):

                    # Calculate full recording duration
                    with wave.open(
                        io.BytesIO(audio_bytes), "rb"
                    ) as wav_file:

                        audio_duration = (
                            wav_file.getnframes()
                            / wav_file.getframerate()
                        )

                    # Save audio temporarily
                    with tempfile.NamedTemporaryFile(
                        suffix=".wav",
                        delete=False
                    ) as temp_file:

                        temp_file.write(audio_bytes)

                        temp_path = Path(temp_file.name)

                    # Whisper inference
                    result = transcribe_audio(temp_path)

                    # Speech feature extraction
                    features = analyse_speech(result)

                    # Add reading-specific features
                    if task_type == "guided_reading":

                        reading_features = analyse_reading(
                            reference_text,
                            result["text"]
                        )

                        features.update(reading_features)

                    features["audio_duration"] = round(
                        audio_duration, 2
                    )

                    # Quality checks
                    quality_warnings = check_recording_quality(
                        features, audio_duration
                    )

                    # Load only compatible history
                    history = load_history(
                        task_type=task_type,
                        passage_id=passage_id
                    )

                    # Compare before saving
                    comparison = compare_to_baseline(
                        features,
                        history,
                        task_type=task_type
                    )

                    st.session_state["analysis"] = {
                        "text": result["text"],
                        "features": features,
                        "comparison": comparison,
                        "warnings": quality_warnings
                    }

            except Exception as error:

                st.error(f"Analysis failed: {error}")

            finally:

                if temp_path is not None:

                    temp_path.unlink(missing_ok=True)

        analysis = st.session_state.get("analysis")

        if analysis is not None:

            features = analysis["features"]

            st.divider()

            st.subheader("Speech analysis results")

            display_metrics(features, task_type)

            with st.expander("View transcription"):

                if reference_text:

                    st.markdown("**Reference passage**")
                    st.write(reference_text)

                st.markdown("**Whisper transcription**")

                st.write(analysis["text"])

            # Recording quality
            st.subheader("Recording quality")

            col1, col2 = st.columns(2)

            col1.metric(
                "Average word probability",
                f"{features['average_word_probability']:.1%}"
            )

            col2.metric(
                "Low-probability words",
                f"{features['low_probability_ratio']:.1%}"
            )

            if analysis["warnings"]:

                for warning in analysis["warnings"]:

                    st.warning(warning)

                st.write(
                    "Please record again before saving "
                    "or comparing this session."
                )

            else:

                st.caption(
                    "Recording passed basic prototype "
                    "quality checks. Accuracy is "
                    "not guaranteed."
                )

                display_comparison(
                    analysis["comparison"]
                )

                display_ai_insights(
                    features,
                    analysis["comparison"],
                    key=audio_id
                )

                confirmed = st.checkbox(
                    "I checked the transcript and confirm "
                    "this is a separate, representative recording.",
                    key=f"confirm_{audio_id}"
                )

                if st.button(
                    "Save session",
                    disabled=(
                        not confirmed
                        or audio_id in saved_ids
                    )
                ):

                    try:

                        save_session(
                            features,
                            task_type=task_type,
                            passage_id=passage_id
                        )

                        saved_ids.add(audio_id)

                        st.rerun()

                    except Exception as error:

                        st.error(f"Saving failed: {error}")

                if audio_id in saved_ids:

                    st.success(
                        "Session saved successfully."
                    )


# ==========================================
# 9. PERSONAL DASHBOARD
# ==========================================

elif page == "Personal Dashboard":

    st.header("Personal speech dashboard")

    task = st.radio(
        "Select assessment history",
        ["Guided reading", "Free speech"],
        horizontal=True
    )

    task_type = (
        "guided_reading"
        if task == "Guided reading"
        else "free_speech"
    )

    if task_type == "guided_reading":

        history = load_history(
            task_type="guided_reading"
        )

        if not history.empty:

            passage_id = st.selectbox(
                "Reference passage ID",
                history["passage_id"].unique()
            )

            history = history[
                history["passage_id"] == passage_id
            ].reset_index(drop=True)

    else:

        history = load_history(
            task_type="free_speech"
        )

    col1, col2 = st.columns(2)

    col1.metric("Total sessions", len(history))

    col2.metric(
        "Reference collection",
        f"{min(len(history), 5)}/5"
    )

    st.progress(min(len(history) / 5, 1.0))

    display_trends(
        history,
        task_type,
        key="personal"
    )


# ==========================================
# 10. SIMULATED DEMONSTRATION
# ==========================================

elif page == "Demo Mode":

    st.header("Longitudinal monitoring demonstration")

    st.warning(
        "All measurements on this page are simulated. "
        "They are not real patient data or evidence "
        "of cognitive decline."
    )

    demo_history = pd.DataFrame({

        "words_per_minute": [
            170, 165, 172, 168, 175, 158, 151
        ],

        "vocabulary_diversity": [
            0.80, 0.78, 0.81, 0.79,
            0.82, 0.76, 0.74
        ],

        "pause_count": [
            5, 4, 5, 6, 4, 7, 8
        ],

        "average_pause_duration": [
            0.60, 0.55, 0.65, 0.58,
            0.62, 0.75, 0.80
        ]
    })

    current_features = {
        "words_per_minute": 140,
        "vocabulary_diversity": 0.72,
        "pause_count": 9,
        "average_pause_duration": 0.90
    }

    st.subheader("Latest simulated recording")

    display_metrics(
        current_features,
        task_type="free_speech"
    )

    comparison = compare_to_baseline(
        current_features,
        demo_history,
        task_type="free_speech"
    )

    display_comparison(comparison)

    display_ai_insights(
        current_features,
        comparison,
        key="demo"
    )

    full_history = pd.concat(
        [
            demo_history,
            pd.DataFrame([current_features])
        ],
        ignore_index=True
    )

    st.subheader("Historical trends")

    display_trends(
        full_history,
        task_type="free_speech",
        key="demo"
    )

    st.caption(
        "Demo sessions are not saved "
        "to your personal history."
    )


# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.caption(
    "CogniTrack AI | AI OpenBuild Hackathon 2026 | "
    "Experimental, non-clinical research prototype."
)
