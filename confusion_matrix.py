# confusion_matrix.py

from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib
matplotlib.use('Agg')  # non-interactive backend, no window needed
import matplotlib.pyplot as plt

true_words = ["hello", "cat", "speech", "noise", "system"]
predicted_words = ["hello", "cap", "speech", "noice", "system"]

labels = list(set(true_words + predicted_words))
cm = confusion_matrix(true_words, predicted_words, labels=labels)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    xticklabels=labels,
    yticklabels=labels,
    fmt="d",
    cmap="Blues",
    linewidths=0.5,
    linecolor="white"
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Phoneme-Level Confusion Matrix")
plt.tight_layout()
plt.savefig("figure_7_3_confusion.png", dpi=150, bbox_inches="tight")
print("Saved figure_7_3_confusion.png")