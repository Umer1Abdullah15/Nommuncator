import argparse
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
from SLD_ConvNet_Assignment_Training_Script import prepare_datasets

def evaluate_model(model_path, data_dir, img_size=64, batch_size=64):
    # Load model
    model = tf.keras.models.load_model(model_path)
    print(f"✅ Loaded model from {model_path}")

    # Prepare datasets
    train_ds, val_ds, test_ds, class_names = prepare_datasets(
        data_dir=data_dir,
        img_size=(img_size, img_size),
        batch_size=batch_size
    )

    # Evaluate accuracy & loss
    loss, acc = model.evaluate(test_ds)
    print(f"📊 Test Accuracy: {acc:.4f}")
    print(f"📉 Test Loss: {loss:.4f}")

    # Collect true labels and predictions
    y_true = np.concatenate([y.numpy() for x, y in test_ds], axis=0)
    y_pred_probs = model.predict(test_ds)   # softmax probabilities
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true_labels = np.argmax(y_true, axis=1)

    # Confusion matrix
    cm = confusion_matrix(y_true_labels, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names,
                yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.savefig("confusion_matrix.png")
    plt.show()

    # Precision, Recall, F1
    print("\n📑 Classification Report (Precision, Recall, F1):")
    print(classification_report(y_true_labels, y_pred, target_names=class_names))

    # AUC-ROC (macro average over all classes)
    try:
        auc = roc_auc_score(y_true, y_pred_probs, multi_class="ovr", average="macro")
        print(f"🧾 AUC-ROC (macro average): {auc:.4f}")
    except Exception as e:
        print("⚠️ Could not compute AUC-ROC:", e)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to trained model (.keras or .h5)")
    parser.add_argument("--data_dir", required=True, help="Path to dataset directory")
    args = parser.parse_args()

    evaluate_model(args.model, args.data_dir)
