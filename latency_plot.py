# latency_plot.py

import matplotlib.pyplot as plt

latencies = [0.8, 1.0, 1.3, 0.9, 1.1, 1.5, 0.7]

plt.figure(figsize=(8,5))

plt.hist(latencies, bins=5)

plt.xlabel("Latency (seconds)")
plt.ylabel("Frequency")
plt.title("End-to-End Transcription Latency Distribution")

plt.savefig("figure_7_4_latency.png")
plt.show()