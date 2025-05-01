import json
import numpy as np
import matplotlib.pyplot as plt
import os

class Prediction:
    def __init__(self, image_index, true_label, predictions):
        self.image_index = image_index
        self.true_label = true_label
        self.predictions = predictions
        self.predicted = predictions.index(max(predictions))

with open("c_model_predictions.json", "r") as f:
    c_output_data = json.load(f)

c_predictions = []
for item in c_output_data:
    predictions = [float(x) for x in item["predictions"]]
    true_label = int(item["true_label"])
    image_index = int(item["image_index"])
    c_predictions.append(Prediction(image_index, true_label, predictions))

with open("tf_predictions.json", "r") as f:
    tf_output_data = json.load(f)

tf_predictions = []
for item in tf_output_data:
    predictions = [float(x) for x in item["predictions"]]
    true_label = int(item["true_label"])
    image_index = int(item["image_index"])
    tf_predictions.append(Prediction(image_index, true_label, predictions))



def compare_models(tf_outputs, c_outputs):
    assert len(tf_outputs) == len(c_outputs), "Mismatched prediction list lengths."

    different_prediction_counter = 0
    average_prediction_difference = 0.0
    highest_prediction_difference = float("-inf")
    lowest_prediction_difference = float("inf")
    a_p_d_counter = 0

    for i in range(len(tf_outputs)):
        tf_pred = tf_outputs[i]
        c_pred = c_outputs[i]

        if tf_pred.predicted != c_pred.predicted:
            different_prediction_counter += 1
            print(f"Discrepancy at input {i}. Actual: {c_pred.true_label} {tf_pred.true_label}")
            print(f"C model: {c_pred.predicted}, certainty: {c_pred.predictions[c_pred.predicted]:.6f}")
            print(f"TF model: {tf_pred.predicted}, certainty: {tf_pred.predictions[tf_pred.predicted]:.6f}")

        a = c_pred.predictions[c_pred.predicted]
        b = tf_pred.predictions[tf_pred.predicted]
        prediction_difference = abs(a - b)

        average_prediction_difference += prediction_difference
        a_p_d_counter += 1

        highest_prediction_difference = max(highest_prediction_difference, prediction_difference)
        lowest_prediction_difference = min(lowest_prediction_difference, prediction_difference)

    average_prediction_difference /= a_p_d_counter

    print(f"Batch size: {len(tf_outputs)}")
    print(f"Disagreement rate: {different_prediction_counter / len(tf_outputs):.6f}")
    print(f"Average prediction difference: {average_prediction_difference:.6f}")
    print(f"Highest prediction difference: {highest_prediction_difference:.6f}")
    print(f"Lowest prediction difference:  {lowest_prediction_difference:.6f}")

def plot_per_class_accuracy(tf_acc, c_acc, class_names, save_path=None):
    x = np.arange(len(class_names))
    tf_values = [tf_acc.get(i, 0) for i in x]
    c_values = [c_acc.get(i, 0) for i in x]

    plt.figure(figsize=(12, 6))
    width = 0.4

    tf_bars = plt.bar(x - width/2, tf_values, width, label="TF")
    c_bars = plt.bar(x + width/2, c_values, width, label="C")

    plt.xticks(x, class_names, rotation=45)
    plt.ylabel("Accuracy")
    plt.title("Per-Class Accuracy Comparison")
    plt.legend()

    for rect in tf_bars:
        height = rect.get_height()
        plt.text(rect.get_x() + rect.get_width()/2.0, height,
                 f"{height:.3f}", ha='center', va='bottom', fontsize=7)

    for rect in c_bars:
        height = rect.get_height()
        plt.text(rect.get_x() + rect.get_width()/2.0, height,
                 f"{height:.3f}", ha='center', va='bottom', fontsize=7)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()


def plot_certainty_difference_histogram(tf_preds, c_preds):
    cert_diffs = [abs(tf.predictions[tf.predicted] - c.predictions[c.predicted]) for tf, c in zip(tf_preds, c_preds)]
    plt.hist(cert_diffs, bins=50, alpha=0.75)
    plt.title("Histogram of Certainty Differences")
    plt.xlabel("Certainty Difference (TF vs C)")
    plt.ylabel("Frequency")
    plt.grid(True)
    plt.show()

from sklearn.metrics import confusion_matrix
import seaborn as sns

def plot_confusion_matrix(predictions, class_names, title="Confusion Matrix"):
    y_true = [p.true_label for p in predictions]
    y_pred = [p.predicted for p in predictions]
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_names, yticklabels=class_names, cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(title)
    plt.show()

def plot_certainty_scatter(tf_preds, c_preds):
    tf_scores = [p.predictions[p.predicted] for p in tf_preds]
    c_scores = [p.predictions[p.predicted] for p in c_preds]

    plt.figure(figsize=(8, 6))
    plt.scatter(tf_scores, c_scores, alpha=0.5)
    plt.xlabel("TF Certainty")
    plt.ylabel("C Certainty")
    plt.title("Certainty Scatter Plot (Predicted Class)")
    plt.plot([0, 1], [0, 1], 'r--')
    plt.grid(True)
    plt.show()

def compare_topk_agreement(tf_preds, c_preds, k=3):
    agreements = 0
    for tf, c in zip(tf_preds, c_preds):
        tf_top = np.argsort(tf.predictions)[-k:][::-1]
        c_top = np.argsort(c.predictions)[-k:][::-1]
        if any(cls in c_top for cls in tf_top):
            agreements += 1
    print(f"Top-{k} class overlap in {agreements}/{len(tf_preds)} samples")


from collections import defaultdict

def per_class_accuracy(predictions):
    class_correct = defaultdict(int)
    class_total = defaultdict(int)
    for p in predictions:
        class_total[p.true_label] += 1
        if p.predicted == p.true_label:
            class_correct[p.true_label] += 1
    return {cls: class_correct[cls] / class_total[cls] for cls in class_total}

def plot_disagreement_details(tf_preds, c_preds, class_names):
    for i, (tf, c) in enumerate(zip(tf_preds, c_preds)):
        if tf.predicted != c.predicted:
            x = np.arange(len(class_names))
            width = 0.35

            plt.figure(figsize=(10, 4))
            tf_bars = plt.bar(x - width/2, tf.predictions, width, label="TF", alpha=0.7)
            c_bars = plt.bar(x + width/2, c.predictions, width, label="C", alpha=0.7)

            for rect in tf_bars:
                height = rect.get_height()
                plt.text(rect.get_x() + rect.get_width()/2, height, f'{height:.4f}', ha='center', va='bottom', rotation=45)
            for rect in c_bars:
                height = rect.get_height()
                plt.text(rect.get_x() + rect.get_width()/2, height, f'{height:.4f}', ha='center', va='bottom', rotation=45)

            plt.axvline(tf.predicted, color="blue", linestyle="--", linewidth=1, label="TF Prediction")
            plt.axvline(c.predicted, color="red", linestyle="--", linewidth=1, label="C Prediction")

            plt.xticks(x, class_names, rotation=45)
            plt.xlabel("Class")
            plt.ylabel("Prediction Confidence")
            plt.title(f"Disagreement on Input {i} (True: {class_names[c.true_label]})")
            plt.legend()
            plt.tight_layout()
            plt.grid(True)
            plt.show()



compare_models(tf_predictions, c_predictions)
plot_certainty_difference_histogram(tf_predictions, c_predictions)
plot_certainty_scatter(tf_predictions, c_predictions)
tf_acc = per_class_accuracy(tf_predictions)
c_acc = per_class_accuracy(c_predictions)

class_names = [str(i) for i in range(10)]  # TODO replace with real class names from
plot_per_class_accuracy(tf_acc, c_acc, class_names)

plot_confusion_matrix(tf_predictions, class_names, title="TensorFlow Confusion Matrix")
plot_confusion_matrix(c_predictions, class_names, title="C Model Confusion Matrix")
compare_topk_agreement(tf_predictions, c_predictions, k=3)
plot_disagreement_details(tf_predictions, c_predictions, class_names)

