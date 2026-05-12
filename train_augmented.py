"""
train_augmented.py

Improved version of your Sign Language Digits training script:
- Adds data augmentation
- Slightly deeper CNN
- Lower learning rate options
- EarlyStopping to prevent overfitting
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


# ------------------------- Model Builder -------------------------
def build_convnet(input_shape=(64,64,3), num_classes=10, dropout_rate=0.3, l2=0.0):
    """Return a compiled Keras model with slightly more capacity."""
    reg = regularizers.l2(l2) if l2 and l2>0.0 else None
    inp = layers.Input(shape=input_shape)

    # Data augmentation block
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomBrightness(0.1),
    ])

    x = data_augmentation(inp)

    # Conv blocks
    x = layers.Conv2D(32, (3,3), padding='same', kernel_regularizer=reg)(x)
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

    # NEW extra conv block for more capacity
    x = layers.Conv2D(256, (3,3), padding='same', kernel_regularizer=reg)(x)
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


# ------------------------- Data Prep -------------------------
def prepare_datasets(data_dir, img_size=(64,64), batch_size=32, seed=123, val_split=0.15, test_split=0.15):
    data_dir = Path(data_dir)
    combined_val = val_split + test_split

    dataset = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir, image_size=img_size, batch_size=batch_size, label_mode='categorical',
        validation_split=combined_val, subset='training', seed=seed)

    val_and_test = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir, image_size=img_size, batch_size=batch_size, label_mode='categorical',
        validation_split=combined_val, subset='validation', seed=seed)

    # Convert val_and_test to numpy and split further
    images, labels = [], []
    for batch in val_and_test:
        images.append(batch[0].numpy())
        labels.append(batch[1].numpy())
    if len(images)==0:
        return dataset, None, None, dataset.class_names
    images = np.vstack(images)
    labels = np.vstack(labels)

    idx = np.arange(len(images))
    np.random.seed(seed)
    np.random.shuffle(idx)
    images, labels = images[idx], labels[idx]

    n_val = int(len(images) * (val_split / combined_val))
    val_images, test_images = images[:n_val], images[n_val:]
    val_labels, test_labels = labels[:n_val], labels[n_val:]

    val_ds = tf.data.Dataset.from_tensor_slices((val_images, val_labels)).batch(batch_size)
    test_ds = tf.data.Dataset.from_tensor_slices((test_images, test_labels)).batch(batch_size)

    return dataset, val_ds, test_ds, dataset.class_names


# ------------------------- Training -------------------------
def compile_and_train(model, train_ds, val_ds, lr, epochs, patience, out_dir, run_name):
    opt = tf.keras.optimizers.Adam(learning_rate=lr)
    model.compile(optimizer=opt, loss='categorical_crossentropy', metrics=['accuracy'])

    callbacks_list = []
    es = callbacks.EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True, verbose=1)
    callbacks_list.append(es)
    ckpt_path = os.path.join(out_dir, 'models', f'{run_name}.keras')
    ensure_dir(os.path.dirname(ckpt_path))
    mc = callbacks.ModelCheckpoint(ckpt_path, monitor='val_loss', save_best_only=True, verbose=1)
    callbacks_list.append(mc)

    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks_list)
    return history, ckpt_path


# ------------------------- Main -------------------------
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', required=True, help='Path to Dataset directory (with folders 0–9)')
    parser.add_argument('--img_size', type=int, default=64)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=80)   # increased epochs
    parser.add_argument('--out_root', default='outputs_aug')
    parser.add_argument('--seed', type=int, default=123)
    return parser.parse_args()


def main():
    args = parse_args()
    out_root = Path(args.out_root) / now_str()
    ensure_dir(out_root)
    ensure_dir(out_root / 'models')
    ensure_dir(out_root / 'plots')

    # Hyperparameter grid
    HYPER_GRID = {
        'batch_size': [args.batch_size],
        'learning_rate': [1e-4, 5e-5],   # smaller learning rates
        'dropout': [0.3, 0.4],
        'l2': [0.0, 1e-4],
        'epochs': [args.epochs],
        'patience': [10],   # allow longer patience
    }

    # Prepare dataset
    train_ds, val_ds, test_ds, class_names = prepare_datasets(
        args.data_dir, img_size=(args.img_size,args.img_size), batch_size=args.batch_size, seed=args.seed)

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    if val_ds: val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
    if test_ds: test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)

    # Train each combination
    keys, values = zip(*HYPER_GRID.items())
    rows = []
    trial = 0
    for combo in itertools.product(*values):
        hp = dict(zip(keys, combo))
        trial += 1
        run_name = f'trial{trial}_bs{hp["batch_size"]}_lr{hp["learning_rate"]}_do{hp["dropout"]}_l2{hp["l2"]}'
        print("\n" + "="*40)
        print("RUN:", run_name)

        model = build_convnet(input_shape=(args.img_size,args.img_size,3),
                              num_classes=len(class_names),
                              dropout_rate=hp['dropout'],
                              l2=hp['l2'])
        model.summary()

        history, ckpt_path = compile_and_train(model, train_ds, val_ds,
                                               lr=hp['learning_rate'],
                                               epochs=hp['epochs'],
                                               patience=hp['patience'],
                                               out_dir=str(out_root),
                                               run_name=run_name)

        # Save history
        hist_path = out_root / f'history_{run_name}.json'
        with open(hist_path, 'w') as f:
            json.dump(history.history, f)

        # Save result row (val accuracy only, test eval can be separate)
        val_acc = max(history.history['val_accuracy'])
        row = {**hp, 'val_accuracy': val_acc}
        rows.append(row)
        pd.DataFrame(rows).to_csv(out_root / 'results.csv', index=False)

    print("\nAll runs completed. Results saved in:", out_root)


if __name__ == '__main__':
    main()
