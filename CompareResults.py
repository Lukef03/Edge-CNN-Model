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
    highest_prediction_difference_index = -1
    lowest_prediction_difference_index = -1
    highest_disagreement_prediction = float("-inf")
    lowest_disagreement_prediction = float("inf")
    highest_disagreement_prediction_index = -1
    lowest_disagreement_prediction_index = -1
    tf_disagreement_advantage = 0
    c_disagreement_advantage = 0
    tf_disagreement_average = 0.0
    c_disagreement_average = 0.0
    tf_lowest_disagreement_prediction = float("inf")
    c_lowest_disagreement_prediction = float("inf")
    tf_highest_disagreement_prediction = float("-inf")
    c_highest_disagreement_prediction = float("-inf")
    a_p_d_counter = 0
    low_variance_counter = 0

    for i in range(len(tf_outputs)):
        tf_pred = tf_outputs[i]
        c_pred = c_outputs[i]

        if tf_pred.predicted != c_pred.predicted:
            different_prediction_counter += 1
            tf_disagreement_average += tf_pred.predictions[tf_pred.predicted]
            c_disagreement_average += c_pred.predictions[c_pred.predicted]
            tf_lowest_disagreement_prediction = min(tf_lowest_disagreement_prediction, tf_pred.predictions[tf_pred.predicted])
            c_lowest_disagreement_prediction = min(c_lowest_disagreement_prediction, c_pred.predictions[c_pred.predicted])
            tf_highest_disagreement_prediction = max(tf_highest_disagreement_prediction, tf_pred.predictions[tf_pred.predicted])
            c_highest_disagreement_prediction = max(c_highest_disagreement_prediction, c_pred.predictions[c_pred.predicted])

            print(f"Discrepancy at input {i}. Actual: {c_pred.true_label} {tf_pred.true_label}")
            print(f"C model: {c_pred.predicted}, certainty: {c_pred.predictions[c_pred.predicted]:.6f}")
            print(f"TF model: {tf_pred.predicted}, certainty: {tf_pred.predictions[tf_pred.predicted]:.6f}")
            if c_pred.predictions[c_pred.predicted] > highest_disagreement_prediction:
                highest_disagreement_prediction = c_pred.predictions[c_pred.predicted]
                highest_disagreement_prediction_index = i
            if c_pred.predictions[c_pred.predicted] < lowest_disagreement_prediction:
                lowest_disagreement_prediction = c_pred.predictions[c_pred.predicted]
                lowest_disagreement_prediction_index = i
            if tf_pred.predicted == tf_pred.true_label and c_pred.predicted != c_pred.true_label:
                tf_disagreement_advantage += 1
            if c_pred.predicted == c_pred.true_label and tf_pred.predicted != tf_pred.true_label:
                c_disagreement_advantage += 1


        a = c_pred.predictions[c_pred.predicted]
        b = tf_pred.predictions[tf_pred.predicted]
        prediction_difference = abs(a - b)

        average_prediction_difference += prediction_difference
        a_p_d_counter += 1
        if prediction_difference < 0.01:
            low_variance_counter += 1
        if prediction_difference > highest_prediction_difference:
            highest_prediction_difference = prediction_difference
            highest_prediction_difference_index = i
        if prediction_difference < lowest_prediction_difference:
            lowest_prediction_difference = prediction_difference
            lowest_prediction_difference_index = i

    if (a_p_d_counter != 0): average_prediction_difference /= a_p_d_counter
    else: average_prediction_difference = 0.0
    if (different_prediction_counter != 0): tf_disagreement_average /= different_prediction_counter
    else: tf_disagreement_average = 0.0
    if (different_prediction_counter != 0): c_disagreement_average /= different_prediction_counter
    else: c_disagreement_average = 0.0
    print(f"Batch size: {len(tf_outputs)}")
    print(f"Disagreement rate: {different_prediction_counter / len(tf_outputs):.9f}")
    print(f"Highest disagreement prediction: {highest_disagreement_prediction:.9f} at index {highest_disagreement_prediction_index}")
    print(f"Lowest disagreement prediction:  {lowest_disagreement_prediction:.9f} at index {lowest_disagreement_prediction_index}")
    print("when both models disagreed:")
    print(f"TF was right: {tf_disagreement_advantage}, which is {((tf_disagreement_advantage / different_prediction_counter) * 100) if different_prediction_counter != 0 else 0}% of disagreements, with an average certainty of {tf_disagreement_average:.6f}")
    print(f"lowest disagreed prediction certainty: {tf_lowest_disagreement_prediction:.9f}")
    print(f"highest disagreed prediction certainty: {tf_highest_disagreement_prediction:.9f}")
    print(f"C was right: {c_disagreement_advantage}, which is {((c_disagreement_advantage / different_prediction_counter) * 100) if different_prediction_counter != 0 else 0}% of disagreements, with an average certainty of {c_disagreement_average:.9f}")
    print(f"lowest disagreed prediction certainty: {c_lowest_disagreement_prediction:.9f}")
    print(f"highest disagreed prediction certainty: {c_highest_disagreement_prediction:.9f}")
    print(f"both models disagreed and both got it wrong: {different_prediction_counter - tf_disagreement_advantage - c_disagreement_advantage}")

    print(f"Average prediction difference: {average_prediction_difference:.9f}")
    print(f"Highest prediction difference: {highest_prediction_difference:.9f} at index {highest_prediction_difference_index}")
    print(f"Lowest prediction difference:  {lowest_prediction_difference:.9f} at index {lowest_prediction_difference_index}")
    print(f"{low_variance_counter / len(tf_outputs):.6f}% of predictions had less than 0.01 difference")

def plot_per_class_accuracy(tf_acc, c_acc, class_names, save_path="results/per_class_accuracy.png"):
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


def plot_certainty_difference_histogram(tf_preds, c_preds, save_path="results/certainty_difference_histogram.png"):
    cert_diffs = [abs(tf.predictions[tf.predicted] - c.predictions[c.predicted]) for tf, c in zip(tf_preds, c_preds)]
    plt.hist(cert_diffs, bins=50, alpha=0.75)
    plt.title("Histogram of Certainty Differences")
    plt.xlabel("Certainty Difference (TF vs C)")
    plt.ylabel("Frequency")
    plt.grid(True)
    plt.savefig(save_path)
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

def plot_certainty_scatter(tf_preds, c_preds, path="results/certainty_scatter.png"):
    tf_scores = [p.predictions[p.predicted] for p in tf_preds]
    c_scores = [p.predictions[p.predicted] for p in c_preds]

    plt.figure(figsize=(8, 6))
    plt.scatter(tf_scores, c_scores, alpha=0.5)
    plt.xlabel("TF Certainty")
    plt.ylabel("C Certainty")
    plt.title("Certainty Scatter Plot (Predicted Class)")
    plt.plot([0, 1], [0, 1], 'r--')
    plt.grid(True)
    plt.savefig(path)
    plt.close()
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

def save_disagreement_details(tf_preds, c_preds, class_names, output_dir="results/disagreements"):
    os.makedirs(output_dir, exist_ok=True)

    for i, (tf, c) in enumerate(zip(tf_preds, c_preds)):
        if tf.predicted != c.predicted:
            x = np.arange(len(class_names))
            width = 0.35
            plt.figure(figsize=(10, 4))

            tf_bars = plt.bar(x - width/2, tf.predictions, width, label="TF", alpha=0.7)
            c_bars = plt.bar(x + width/2, c.predictions, width, label="C", alpha=0.7)

            for rect in tf_bars:
                height = rect.get_height()
                plt.text(rect.get_x() + rect.get_width()/2, height, f'{height:.6f}', ha='center', va='bottom', fontsize=7, rotation=45)
            for rect in c_bars:
                height = rect.get_height()
                plt.text(rect.get_x() + rect.get_width()/2, height, f'{height:.6f}', ha='center', va='bottom', fontsize=7, rotation=45)

            plt.axvline(tf.predicted, color="blue", linestyle="--", linewidth=1, label="TF Prediction")
            plt.axvline(c.predicted, color="red", linestyle="--", linewidth=1, label="C Prediction")

            plt.xticks(x, class_names, rotation=45)
            plt.xlabel("Class")
            plt.ylabel("Prediction Confidence")
            plt.title(f"Disagreement on Input {i} (True: {class_names[c.true_label]})")
            plt.legend()
            plt.tight_layout()
            plt.grid(True)

            filename = os.path.join(output_dir, f"disagreement_{i:04d}.png")
            plt.savefig(filename)
            plt.close()

def plot_disagreement_advantage(tf_preds, c_preds, save_path="results/disagreement_advantage.png"):
    tf_right = 0
    c_right = 0
    both_wrong = 0

    for tf, c in zip(tf_preds, c_preds):
        if tf.predicted != c.predicted:
            tf_correct = tf.predicted == tf.true_label
            c_correct = c.predicted == c.true_label

            if tf_correct and not c_correct:
                tf_right += 1
            elif c_correct and not tf_correct:
                c_right += 1
            else:
                both_wrong += 1

    categories = ["TF correct", "C correct", "Both wrong"]
    values = [tf_right, c_right, both_wrong]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(categories, values, color=["blue", "red", "gray"])
    for rect in bars:
        height = rect.get_height()
        plt.text(rect.get_x() + rect.get_width()/2, height, f'{height}', ha='center', va='bottom', fontsize=9)

    plt.title("Disagreement Outcomes")
    plt.ylabel("Number of Samples")
    plt.grid(True, axis='y')
    plt.savefig(save_path)
    plt.show()
    plt.close()

def plot_prediction_differences(tf_preds, c_preds, save_path="results/prediction_difference_line.png"):
    differences = [abs(tf.predictions[tf.predicted] - c.predictions[c.predicted]) for tf, c in zip(tf_preds, c_preds)]
    plt.figure(figsize=(10, 4))
    plt.plot(differences, marker='o', linestyle='-', alpha=0.7)
    plt.title("Prediction Certainty Differences (TF vs C)")
    plt.xlabel("Input Index")
    plt.ylabel("Absolute Certainty Difference")
    # plt.ylim(0, 1)
    plt.xlim(0, 10000)
    plt.grid(True)

    plt.savefig(save_path)
    plt.show()
    plt.close()

def plot_confusion_matrix_difference(tf_preds, c_preds, class_names, save_path="results/confusion_matrix_difference.png"):
    from sklearn.metrics import confusion_matrix

    tf_y_true = [p.true_label for p in tf_preds]
    tf_y_pred = [p.predicted for p in tf_preds]
    c_y_true = [p.true_label for p in c_preds]
    c_y_pred = [p.predicted for p in c_preds]

    tf_cm = confusion_matrix(tf_y_true, tf_y_pred, labels=range(len(class_names)))
    c_cm = confusion_matrix(c_y_true, c_y_pred, labels=range(len(class_names)))

    diff_cm = c_cm - tf_cm

    plt.figure(figsize=(8, 6))
    sns.heatmap(diff_cm, annot=True, fmt="+d", center=0, cmap="bwr",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix Difference (C - TF)")

    if save_path:
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()

def plot_certainty_vs_difference_by_model(tf_preds, c_preds, save_path="results/certainty_vs_difference_by_model.png"):
    avg_certainties = []
    certainty_differences = []
    tf_certainties = []
    c_certainties = []
    for tf, c in zip(tf_preds, c_preds):

        tf_certainties.append(tf.predictions[tf.predicted])
        c_certainties.append(c.predictions[c.predicted])
        avg_cert = (tf_certainties[-1] + c_certainties[-1]) / 2
        diff = abs(tf_certainties[-1] - c_certainties[-1])

        avg_certainties.append(avg_cert)
        certainty_differences.append(diff)

    plt.figure(figsize=(10, 6))
    plt.scatter(avg_certainties, tf_certainties, alpha=0.5, color='blue')
    plt.scatter(avg_certainties, c_certainties, alpha=0.5, color='orange')

    plt.xlabel("Average Prediction Certainty (TF & C)")
    plt.ylabel("Certainty Difference |TF - C|")
    plt.title("Certainty vs Certainty Difference")
    plt.grid(True)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()


def plot_certainty_vs_difference(tf_preds, c_preds, save_path="results/certainty_vs_difference.png"):
    avg_certainties = []
    certainty_differences = []

    for tf, c in zip(tf_preds, c_preds):
        tf_cert = tf.predictions[tf.predicted]
        c_cert = c.predictions[c.predicted]
        avg_cert = (tf_cert + c_cert) / 2
        diff = abs(tf_cert - c_cert)

        avg_certainties.append(avg_cert)
        certainty_differences.append(diff)

    plt.figure(figsize=(10, 6))
    plt.scatter(avg_certainties, certainty_differences, alpha=0.5)
    plt.xlabel("Average Prediction Certainty (TF & C)")
    plt.ylabel("Certainty Difference |TF - C|")
    plt.title("Certainty vs Certainty Difference")
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(save_path)
    plt.show()
    plt.close()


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

# save_disagreement_details(tf_predictions, c_predictions, class_names)
plot_disagreement_advantage(tf_predictions, c_predictions)
plot_prediction_differences(tf_predictions, c_predictions)
plot_confusion_matrix_difference(tf_predictions, c_predictions, class_names)
plot_certainty_vs_difference(tf_predictions, c_predictions)
plot_certainty_vs_difference_by_model(tf_predictions, c_predictions)
#plot_disagreement_details(tf_predictions, c_predictions, class_names)