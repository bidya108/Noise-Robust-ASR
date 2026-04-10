from flask import Flask, render_template, request
import os
import re
import tempfile
import subprocess
from collections import Counter

import whisper
import librosa
import soundfile as sf
import noisereduce as nr

app = Flask(__name__)

# ----------------------------
# Model loading
# ----------------------------
# Use "small" for better quality than "base"
# If too slow on your laptop, change back to "base"
model = whisper.load_model("base")


# ----------------------------
# Audio utilities
# ----------------------------
def convert_to_wav_if_needed(input_path: str) -> str:
    ext = os.path.splitext(input_path)[1].lower()

    if ext == ".wav":
        return input_path

    wav_path = input_path + ".wav"

    command = [
        "ffmpeg",
        "-y",
        "-i", input_path,
        "-ar", "16000",
        "-ac", "1",
        wav_path
    ]

    subprocess.run(
        command,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )
    return wav_path


def normalize_audio(input_path: str) -> str:
    y, sr = librosa.load(input_path, sr=16000, mono=True)

    # normalize volume safely
    max_val = max(abs(y)) if len(y) > 0 else 0
    if max_val > 0:
        y = y / max_val

    output_path = input_path.replace(".wav", "_norm.wav")
    sf.write(output_path, y, sr)
    return output_path


def denoise_audio(input_path: str) -> str:
    y, sr = librosa.load(input_path, sr=16000, mono=True)

    reduced = nr.reduce_noise(
        y=y,
        sr=sr,
        prop_decrease=1.0
    )

    output_path = input_path.replace(".wav", "_clean.wav")
    sf.write(output_path, reduced, sr)
    return output_path


# ----------------------------
# Text cleaning utilities
# ----------------------------
def remove_long_repetitions(text: str) -> str:
    words = text.split()
    if not words:
        return text

    cleaned = []
    repeat_count = 0

    for i, word in enumerate(words):
        if i > 0 and word.lower() == words[i - 1].lower():
            repeat_count += 1
        else:
            repeat_count = 0

        # allow at most 1 duplicate, remove longer loops
        if repeat_count < 1:
            cleaned.append(word)

    return " ".join(cleaned)


def remove_repeated_phrases(text: str) -> str:
    # remove repeated short phrases like "I am sorry I am sorry I am sorry"
    text = re.sub(r'\b(.{1,40}?)\b(?:\s+\1\b){2,}', r'\1', text, flags=re.IGNORECASE)
    return text


def clean_text(text: str) -> str:
    text = text.strip()

    # remove weird characters but keep punctuation
    text = re.sub(r"[^a-zA-Z0-9\s.,!?'\-]", " ", text)

    # collapse spaces
    text = re.sub(r"\s+", " ", text).strip()

    text = remove_long_repetitions(text)
    text = remove_repeated_phrases(text)

    # collapse spaces again after regex cleanup
    text = re.sub(r"\s+", " ", text).strip()

    return text


def looks_like_garbage(text: str) -> bool:
    if not text or len(text.split()) < 2:
        return True

    words = text.lower().split()
    counts = Counter(words)
    most_common_count = counts.most_common(1)[0][1]

    # too much repetition
    if most_common_count / max(len(words), 1) > 0.25:
        return True

    return False


def domain_autocorrect(text: str) -> str:
    replacements = {
        "goddess": "Scottish",
        "integeral": "integral",
        "matrics": "matrix",
        "calculas": "calculus",
        "statastics": "statistics",
    }

    words = text.split()
    corrected = [replacements.get(w.lower(), w) for w in words]
    return " ".join(corrected)


# ----------------------------
# Main transcription pipeline
# ----------------------------
def transcribe(audio_path: str) -> str:
    temp_files = []

    try:
        wav_path = convert_to_wav_if_needed(audio_path)
        if wav_path != audio_path:
            temp_files.append(wav_path)

        norm_path = normalize_audio(wav_path)
        temp_files.append(norm_path)

        clean_path = denoise_audio(norm_path)
        temp_files.append(clean_path)

        result = model.transcribe(
            clean_path,
            language="en",
            temperature=0.0,
            no_speech_threshold=0.8,
            logprob_threshold=-1.0,
            condition_on_previous_text=False,
            fp16=False
        )

        text = result.get("text", "").strip()
        text = clean_text(text)
        text = domain_autocorrect(text)

        if looks_like_garbage(text):
            return "The audio is too noisy or unclear for reliable transcription. Please speak closer to the microphone or use a cleaner recording."

        return text

    finally:
        for f in temp_files:
            if os.path.exists(f):
                os.remove(f)


# ----------------------------
# Routes
# ----------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    output = ""

    if request.method == "POST":
        if "audio" not in request.files:
            return render_template("index.html", output="No audio file received.")

        file = request.files["audio"]

        if file.filename == "":
            return render_template("index.html", output="No file selected.")

        suffix = os.path.splitext(file.filename)[1]
        if suffix == "":
            suffix = ".wav"

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_audio:
            temp_path = temp_audio.name
            file.save(temp_path)

        try:
            output = transcribe(temp_path)
        except Exception as e:
            output = f"Error during transcription: {str(e)}"
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    return render_template("index.html", output=output)


if __name__ == "__main__":
    app.run(debug=True)