# CogniTrack AI

### Speech. Patterns. Awareness.

CogniTrack AI is an AI-assisted longitudinal speech monitoring prototype developed for the AI OpenBuild Hackathon 2026.

## Overview

CogniTrack explores how artificial intelligence can support awareness of changes in speech patterns through repeatable speech exercises, personalised statistical baselines and accessible AI-generated insights.

The project originated from a university module concept and was developed into an interactive software prototype.

## Features

- AI-generated reading passages
- Guided reading and spontaneous speech exercises
- Local speech recognition using Whisper
- Word-level speech timestamps
- Speech rate and vocabulary diversity analysis
- Estimated pause detection
- Reference text and transcription comparison
- Personalised statistical baseline monitoring
- Generative AI descriptive insights
- Interactive historical dashboards
- Simulated longitudinal demonstration mode

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web interface |
| Whisper | Automatic speech recognition |
| Qwen | Generative AI |
| Ollama | Local LLM hosting and REST API |
| PyTorch | Deep learning framework |
| Pandas | Data processing |
| JiWER | Reference text comparison |
| FFmpeg | Audio processing |
| CSV | Historical data storage |

## System Architecture

The application integrates two pretrained AI models with custom statistical and analytical algorithms.

1. Qwen generates a reference reading passage.
2. The user records their speech through Streamlit.
3. Whisper transcribes the recording and extracts word-level timestamps.
4. Python algorithms extract speech and reading characteristics.
5. Statistical algorithms compare compatible recordings against a personalised reference baseline.
6. Qwen generates descriptive explanations from the calculated measurements.
7. The dashboard displays historical trends and observations.

## Project Structure

| File | Responsibility |
|---|---|
| app.py | Main Streamlit application |
| speech.py | Whisper speech recognition |
| analysis.py | Speech and reading feature extraction |
| storage.py | Historical session management |
| baseline.py | Statistical baseline comparison |
| llm.py | Ollama REST API integration |
| insights.py | AI-generated descriptive insights |
| passages.py | Reading passage generation and persistence |
| test_reading.py | Reference text comparison testing |
| requirements.txt | Python dependencies |

## Installation and Setup

### Prerequisites

- Python
- Git
- FFmpeg
- Ollama

### 1. Clone the repository

```bash
git clone https://github.com/Javier1704/CogniTrack.git
cd CogniTrack
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate on macOS or Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Download the language model

Install Ollama from https://ollama.com/ and run:

```bash
ollama pull qwen2.5:3b
```

Ensure Ollama is running before launching the application.

Whisper downloads its pretrained model weights automatically during the initial transcription.

### 5. Launch CogniTrack

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

## How to Use

1. Select guided reading or free speech.
2. Provide consent and record your voice.
3. Analyse the recording.
4. Review the transcription and extracted measurements.
5. Optionally save the numerical speech features.
6. View historical recordings through the Personal Dashboard.
7. Use Demo Mode to explore simulated longitudinal comparisons and AI-generated insights.

## Development Challenges

During development, the language model frequently generated reading passages that did not satisfy the required word count.

This was addressed through example-based prompting, output validation, corrective feedback and automatic retries.

Statistical calculation errors were also identified and resolved through independent module testing and debugging.

## Privacy and Responsible AI

The application is designed for local, single-user demonstration.

Numerical speech features are stored locally. Temporary audio files are removed after processing.

Private recordings and historical session data are excluded from the public repository.

## Limitations

CogniTrack AI is an experimental, non-clinical research prototype.

It does not diagnose dementia, establish cognitive impairment or provide medical risk predictions.

Speech measurements may be influenced by fatigue, stress, accent, recording conditions and task familiarity. AI transcription and generated explanations may also contain errors.

The baseline methodology, reading passages and recording quality thresholds have not been clinically validated.

Simulated longitudinal data is used for demonstration purposes and does not represent actual patient outcomes.

## Future Development

- Clinical and longitudinal dataset evaluation
- Multilingual speech analysis
- Advanced acoustic and linguistic feature extraction
- Additional cognitive exercises
- Machine learning-based longitudinal anomaly detection
- Accessibility improvements for older adults
- Collaboration with healthcare researchers

## AI Assistance and Acknowledgements

ChatGPT was used as a technical learning and development assistant for architecture planning, code generation, debugging and documentation.

The project incorporates existing pretrained Whisper and Qwen models alongside open-source software libraries.

Developed for the AI OpenBuild Hackathon 2026.
