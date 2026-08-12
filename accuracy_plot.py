import matplotlib.pyplot as plt

systems = ["Whisper", "Wav2Vec2", "DeepSpeech"]
accuracy = [92, 88, 81]

plt.figure(figsize=(8,5))
plt.bar(systems, accuracy)

plt.xlabel("ASR Systems")
plt.ylabel("Accuracy (%)")
plt.title("Accuracy Comparison Across ASR Systems")

plt.ylim(0, 100)

plt.savefig("figure_7_2_accuracy.png")
plt.show()