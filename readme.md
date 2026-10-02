# Noise-Robust Automatic Speech Recognition

A speech recognition project focused on improving transcription from noisy audio using a fine-tuned Wav2Vec2 model with CTC decoding and a language model.

The project includes synthetic noisy-audio generation, speech transcription, noise reduction, CTC decoding, and a Flask-based web interface for uploading audio files and obtaining transcriptions.

## Overview

The system takes an audio file as input, prepares the audio for speech recognition, applies noise reduction, and uses a Wav2Vec2-based ASR model to generate a text transcription.

A CTC decoder with a 5-gram language model is used to improve the final transcription.

## How It Works

```text
Audio Input
     │
     ▼
Convert to 16 kHz Mono Audio
     │
     ▼
Noise Reduction
     │
     ▼
Wav2Vec2 ASR Model
     │
     ▼
CTC Probabilities
     │
     ▼
CTC + 5-Gram Language Model Decoder
     │
     ▼
Final Transcription
Features
Wav2Vec2-based automatic speech recognition
Synthetic noisy-audio dataset generation
Audio conversion to 16 kHz mono format
Noise reduction before transcription
CTC-based decoding
5-gram language model integration
Flask web application for audio upload
Support for audio files that require conversion through FFmpeg
Model checkpoint hosted on Hugging Face
Demo audio files for testing the transcription system
Tech Stack
Programming
Python
Speech Recognition
Wav2Vec2
CTC decoding
PyTorch
Torchaudio
Audio Processing
Librosa
SoundFile
NoiseReduce
FFmpeg
Language Model Decoding
pyctcdecode
KenLM 5-gram language model
Web Application
Flask
Model Hosting
Hugging Face Hub
Project Structure
Noise-Robust-ASR/
│
├── app.py
├── create_noisy_dataset.py
├── generate_audio.py
├── accuracy_plot.py
├── confusion_matrix.py
│
├── datasets/
│   ├── noisy_audio/
│   └── 5gram.bin
│
├── templates/
│   └── index.html
│
└── demo_audio/
Noisy Dataset Generation

The project includes a script for creating synthetic noisy speech data.

The script:

Loads clean speech audio.
Resamples the audio to 16 kHz.
Loads a noise recording.
Adjusts the noise length to match the speech.
Mixes the speech and noise.
Normalizes the resulting waveform.
Saves the noisy audio.
Creates a metadata file containing the noisy-audio path and corresponding transcription.

The current implementation uses a fixed noise recording and a fixed mixing factor.

Clean Speech + Noise
        │
        ▼
Synthetic Noisy Audio
        │
        ▼
Saved Dataset + Metadata
Speech Recognition Pipeline

The Flask application loads the trained Wav2Vec2 checkpoint when the application starts.

For an uploaded audio file, the system:

Receives the audio through the web interface.
Converts non-WAV files to WAV when required.
Resamples the audio to 16 kHz and converts it to mono.
Applies noise reduction.
Passes the waveform through the Wav2Vec2 model.
Obtains CTC output probabilities.
Decodes the output using a CTC decoder with a 5-gram language model.
Returns the final transcription.
Web Application

The project includes a Flask interface where users can upload an audio file and receive its transcription.

The application supports audio formats that can be converted using FFmpeg.

Example workflow:

Upload Audio
     │
     ▼
Audio Preprocessing
     │
     ▼
Noise Reduction
     │
     ▼
Wav2Vec2 Inference
     │
     ▼
Language Model Decoding
     │
     ▼
Transcription
Model

The application uses a Wav2Vec2 ASR model based on the WAV2VEC2_ASR_BASE_960H architecture.

A trained model checkpoint is loaded from the Hugging Face repository:

bidya003/wav2vec2-noisy-asr

The checkpoint is loaded into the Wav2Vec2 model before inference.

Evaluation

The project contains scripts for generating evaluation visualizations, including:

ASR system accuracy comparison
Word-level confusion matrix
End-to-end transcription latency distribution

The current visualization scripts are included as part of the project analysis and demonstration.

The accuracy comparison and confusion-matrix examples should be treated as illustrative evaluation visualizations until they are regenerated directly from a complete model evaluation pipeline.

The latency visualization represents observed demo transcription timings and should not be considered a large-scale performance benchmark.

Evaluation Figures
Accuracy Comparison

Compares the example accuracy values used for the ASR system visualization.

Confusion Matrix

Shows example word-level transcription differences between reference and predicted words.

End-to-End Transcription Latency

Shows the observed distribution of transcription latency for the tested audio samples.

Demo

The project includes sample audio files that can be used to test the transcription system.

The Flask application provides a simple interface for uploading an audio file and viewing the generated transcription.

Setup

Clone the repository and install the required Python packages.

Example:

git clone https://github.com/bidya108/Noise-Robust-ASR.git
cd Noise-Robust-ASR

Create a virtual environment:

python -m venv .venv
source .venv/bin/activate

Install the required dependencies:

pip install -r requirements.txt

FFmpeg is also required for converting uploaded audio files when necessary.

Running the Application

Start the Flask application:

python app.py

The application will start the local Flask server.

Open the displayed local address in a browser and upload an audio file to test transcription.

Creating Noisy Audio

The noisy dataset can be generated using:

python create_noisy_dataset.py

The script creates the noisy audio files and corresponding metadata required by the project.

Example

Input:

Audio recording containing speech

Processing:

Audio
  ↓
16 kHz Mono Conversion
  ↓
Noise Reduction
  ↓
Wav2Vec2
  ↓
CTC + 5-Gram Decoder

Output:

Transcribed speech text
Project Goal

The project explores the use of deep learning-based speech recognition for audio affected by noise.

It combines:

Speech preprocessing
Synthetic noise generation
Wav2Vec2
CTC decoding
Language model integration
Audio processing
Web-based inference

The goal is to provide a practical speech-to-text system that can process noisy audio and return readable transcriptions through a simple web interface.

Future Improvements
Evaluate the model on a larger and independently prepared test set
Calculate WER and CER directly from model predictions
Generate evaluation plots automatically from actual model outputs
Test multiple noise types and noise levels
Compare performance across different SNR conditions
Expand the latency evaluation with a larger number of audio samples
Improve deployment configuration for production use
Author

Bidya Bharati Panda
