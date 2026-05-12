"""
SLD_ConvNet_Assignment_Training_Script.py

Purpose:
- Full training pipeline for "Sign Language Digits" (0-9) dataset (64x64 images)
- Implements: data loading, augmentation, model definition, hyperparameter sweep,
  training with EarlyStopping and ModelCheckpoint, evaluation (confusion matrix,
  accuracy, precision, recall, AUC-ROC), visualizations, and result export.

How to use:
1. Place dataset on disk with structure: Dataset/{train,val,test}/{0,1,...,9}/image.png
   - If you only have one folder, the script can split into train/val/test.
2. Install requirements: pip install -r requirements.txt
   (tensorflow, scikit-learn, matplotlib, pandas, seaborn)
3. Run: python SLD_ConvNet_Assignment_Training_Script.py --data_dir PATH_TO_Dataset

Outputs produced in ./outputs/YYYYMMDD-HHMMSS/:
- models/ best model (.h5)
- results.csv with hyperparameter trials and metrics
- plots: loss/acc curves, confusion matrix, ROC curves
- logs: training history pickle

Notes:
- This script is intentionally conservative (small default epochs) so you can start
  quick experiments locally and then increase epochs when using a GPU.
- Edit HYPERPARAMS grid below for larger sweeps.

"""

import os
import argparse
import datetime
import json
import itertools
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers, callbacks

# ------------------------- Utilities -------------------------

def now_str():
    return datetime.datetime.now().strftime('%Y%m%d-%H%M%S')


def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)


# ------------------------- Model builder -------------------------

def build_convnet(input_shape=(64,64,3), num_classes=10, dropout_rate=0.3, l2=0.0):
    """Return a compiled Keras model."""
    reg = regularizers.l2(l2) if l2 and l2>0.0 else None
    inp = layers.Input(shape=input_shape)

    x = layers.Conv2D(32, (3,3), padding='same', kernel_regularizer=reg)(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2,2))(x)

    x = layers.Conv2D(64, (3,3), padding='same', kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2,2))(x)

    x = layers.Conv2D(128, (3,3), padding='same', kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2,2))(x)

    x = layers.GlobalAveragePooling2D()(x)
    if dropout_rate and dropout_rate>0.0:
        x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(128, activation='relu', kernel_regularizer=reg)(x)
    if dropout_rate and dropout_rate>0.0:
        x = layers.Dropout(dropout_rate/2)(x)
    out = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inputs=inp, outputs=out)
    return model


# ------------------------- Training/eval pipeline -------------------------

def prepare_datasets(data_dir, img_size=(64,64), batch_size=32, seed=123, val_split=0.15, test_split=0.15):
    """
    Tries to find train/val/test folders. If only a single folder 'Dataset' exists with
    class subfolders, then creates an on-the-fly split using image_dataset_from_directory
    with validation_split and later splits val into val+test.
    Returns: train_ds, val_ds, test_ds, class_names
    """
    data_dir = Path(data_dir)
    # If structure already has train/val/test
    if (data_dir / 'train').exists():
        train_dir = data_dir / 'train'
        val_dir = data_dir / 'val' if (data_dir / 'val').exists() else data_dir / 'validation'
        test_dir = data_dir / 'test'
        train_ds = tf.keras.preprocessing.image_dataset_from_directory(
            train_dir, image_size=img_size, batch_size=batch_size, label_mode='categorical', seed=seed)
        val_ds = None
        test_ds = None
        if val_dir and val_dir.exists():
            val_ds = tf.keras.preprocessing.image_dataset_from_directory(
                val_dir, image_size=img_size, batch_size=batch_size, label_mode='categorical', seed=seed)
        if test_dir and test_dir.exists():
            test_ds = tf.keras.preprocessing.image_dataset_from_directory(
                test_dir, image_size=img_size, batch_size=batch_size, label_mode='categorical', seed=seed)
        class_names = train_ds.class_names
        return train_ds, val_ds, test_ds, class_names

    # Otherwise use single folder and split
    # We request val_split + test_split combined as validation split, then split that part into val/test
    combined_val = val_split + test_split
    dataset = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir, image_size=img_size, batch_size=batch_size, label_mode='categorical',
        validation_split=combined_val, subset='training', seed=seed)
    val_and_test = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir, image_size=img_size, batch_size=batch_size, label_mode='categorical',
        validation_split=combined_val, subset='validation', seed=seed)

    # Convert val_and_test to numpy to split further (small dataset makes this feasible). If large, consider alternate splitting.
    images = []
    labels = []
    for batch in val_and_test:
        images.append(batch[0].numpy())
        labels.append(batch[1].numpy())
    if len(images)==0:
        # edge case: combined_val small, no val/test
        return dataset, None, None, dataset.class_names
    images = np.vstack(images)
    labels = np.vstack(labels)
    # shuffle
    idx = np.arange(len(images))
    np.random.seed(seed)
    np.random.shuffle(idx)
    images = images[idx]
    labels = labels[idx]
    n_val = int(len(images) * (val_split / combined_val))
    val_images, test_images = images[:n_val], images[n_val:]
    val_labels, test_labels = labels[:n_val], labels[n_val:]

    val_ds = tf.data.Dataset.from_tensor_slices((val_images, val_labels)).batch(batch_size)
    test_ds = tf.data.Dataset.from_tensor_slices((test_images, test_labels)).batch(batch_size)

    return dataset, val_ds, test_ds, dataset.class_names


def compile_and_train(model, train_ds, val_ds, lr, epochs, patience, out_dir, run_name):
    opt = tf.keras.optimizers.Adam(learning_rate=lr)
    model.compile(optimizer=opt, loss='categorical_crossentropy', metrics=['accuracy'])

    callbacks_list = []
    es = callbacks.EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True, verbose=1)
    callbacks_list.append(es)
    ckpt_path = os.path.join(out_dir, 'models', f'{run_name}.h5')
    ensure_dir(os.path.dirname(ckpt_path))
    mc = callbacks.ModelCheckpoint(ckpt_path, monitor='val_loss', save_best_only=True, verbose=1)
    callbacks_list.append(mc)

    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks_list)
    return history, ckpt_path


def evaluate_model(model, test_ds, class_names, out_dir, run_name):
    # Collect predictions
    y_true = []
    y_pred = []
    y_score = []
    for x, y in test_ds:
        probs = model.predict(x)
        preds = np.argmax(probs, axis=1)
        truths = np.argmax(y.numpy(), axis=1)
        y_true.extend(truths.tolist())
        y_pred.extend(preds.tolist())
        y_score.extend(probs.tolist())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_score = np.array(y_score)

    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)

    # AUC (one-vs-rest)
    try:
        y_true_bin = tf.keras.utils.to_categorical(y_true, num_classes=len(class_names))
        auc = roc_auc_score(y_true_bin, y_score, average='macro', multi_class='ovo')
    except Exception as e:
        auc = None

    # Save confusion matrix
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'Confusion Matrix - {run_name}')
    ensure_dir(out_dir)
    cm_path = os.path.join(out_dir, f'confusion_{run_name}.png')
    plt.savefig(cm_path)
    plt.close()

    # ROC curves per class
    roc_paths = []
    if auc is not None:
        plt.figure(figsize=(8,6))
        for i in range(len(class_names)):
            fpr, tpr, _ = roc_curve(y_true_bin[:,i], y_score[:,i])
            plt.plot(fpr, tpr, label=f'{class_names[i]} (AUC={roc_auc_score(y_true_bin[:,i], y_score[:,i]):.2f})')
        plt.plot([0,1],[0,1],'k--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves')
        plt.legend()
        roc_path = os.path.join(out_dir, f'roc_{run_name}.png')
        plt.savefig(roc_path)
        plt.close()
        roc_paths.append(roc_path)

    metrics = {
        'accuracy': report['accuracy'],
        'macro_precision': np.mean([report[c]['precision'] for c in class_names]),
        'macro_recall': np.mean([report[c]['recall'] for c in class_names]),
        'macro_f1': np.mean([report[c]['f1-score'] for c in class_names]),
        'roc_auc_macro': auc,
        'confusion_matrix_path': cm_path,
    }

    return metrics, report


# ------------------------- Main routine -------------------------

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', required=True, help='Path to Dataset directory')
    parser.add_argument('--img_size', type=int, default=64, help='Image size (square)')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--out_root', default='outputs')
    parser.add_argument('--seed', type=int, default=123)
    return parser.parse_args()


def main():
    args = parse_args()
    out_root = Path(args.out_root) / now_str()
    ensure_dir(out_root)
    ensure_dir(out_root / 'models')
    ensure_dir(out_root / 'plots')

    # Hyperparameter grid (small example). Extend as needed.
    HYPER_GRID = {
        'batch_size': [args.batch_size],
        'learning_rate': [1e-3, 5e-4],
        'dropout': [0.2, 0.4],
        'l2': [0.0, 1e-4],
        'epochs': [args.epochs],
        'patience': [5],
    }

    # Prepare dataset (note: batch_size here is used as a default; will recreate ds per trial if batch_size changes)
    train_ds, val_ds, test_ds, class_names = prepare_datasets(args.data_dir, img_size=(args.img_size,args.img_size), batch_size=args.batch_size, seed=args.seed)

    # Prefetch for performance
    AUTOTUNE = tf.data.AUTOTUNE
    if train_ds is not None:
        train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    if val_ds is not None:
        val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
    if test_ds is not None:
        test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)

    # Iterate grid
    keys, values = zip(*HYPER_GRID.items())
    rows = []
    trial = 0
    for combo in itertools.product(*values):
        hp = dict(zip(keys, combo))
        trial += 1
        run_name = f'trial{trial}_bs{hp["batch_size"]}_lr{hp["learning_rate"]}_do{hp["dropout"]}_l2{hp["l2"]}'
        print('\n' + '='*40)
        print('RUN:', run_name)

        # If batch_size differs from base, rebuild datasets
        if hp['batch_size'] != args.batch_size:
            train_ds, val_ds, test_ds, class_names = prepare_datasets(args.data_dir, img_size=(args.img_size,args.img_size), batch_size=hp['batch_size'], seed=args.seed)
            train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
            if val_ds: val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
            if test_ds: test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)

        model = build_convnet(input_shape=(args.img_size,args.img_size,3), num_classes=len(class_names), dropout_rate=hp['dropout'], l2=hp['l2'])
        model.summary()

        history, ckpt_path = compile_and_train(model, train_ds, val_ds, lr=hp['learning_rate'], epochs=hp['epochs'], patience=hp['patience'], out_dir=str(out_root), run_name=run_name)

        # Load best weights
        model.load_weights(ckpt_path)

        if test_ds is not None:
            metrics, report = evaluate_model(model, test_ds, class_names, str(out_root/'plots'), run_name)
        else:
            metrics = {'accuracy': None}
            report = {}

        # Save trial result
        row = {**hp, **metrics}
        rows.append(row)
        # Save intermediate results
        df = pd.DataFrame(rows)
        df.to_csv(out_root / 'results.csv', index=False)

        # Save history
        hist_path = out_root / f'history_{run_name}.json'
        with open(hist_path, 'w') as f:
            json.dump(history.history, f)

    print('\nAll runs completed. Results saved in:', out_root)

if __name__=='__main__':
    main()
