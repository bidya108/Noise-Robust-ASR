import matplotlib.pyplot as plt

# Signal-to-Noise Ratios
snr_levels = [20, 10, 5, 0, -5]

# Example WER values (%)
# Lower is better

whisper_wer = [8, 12, 18, 27, 40]
wav2vec_wer = [10, 18, 30, 45, 62]

plt.figure(figsize=(8,5))

plt.plot(
    snr_levels,
    whisper_wer,
    marker='o',
    linewidth=2,
    label='Whisper-Base'
)

plt.plot(
    snr_levels,
    wav2vec_wer,
    marker='s',
    linewidth=2,
    label='Wav2Vec2-Base'
)

plt.xlabel("Signal-to-Noise Ratio (dB)")
plt.ylabel("Word Error Rate (%)")

plt.title("WER vs Signal-to-Noise Ratio (SNR)")

plt.gca().invert_xaxis()

plt.legend()

plt.grid(True)

plt.savefig("wer_vs_snr.png")

plt.show()