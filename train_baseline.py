import tensorflow as tf
import pandas as pd
import os
import json
from data_loader import get_mnist_data, create_dataset
from model import build_mtl_model

def train_baseline():
    # Setup
    RESULTS_DIR = 'results'
    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR)

    # Hyperparameters (short for quick demo, but enough to show dynamics)
    BATCH_SIZE = 64
    EPOCHS = 3 
    LR = 0.001
    SUBSET = 0.1 # Use 10% of data for speed

    # Data
    (x_train, y_train_f, y_train_c), (x_test, y_test_f, y_test_c) = get_mnist_data(subset_fraction=SUBSET)
    train_ds = create_dataset(x_train, y_train_f, y_train_c, batch_size=BATCH_SIZE)
    test_ds = create_dataset(x_test, y_test_f, y_test_c, batch_size=BATCH_SIZE, training=False)

    # Model
    model, _ = build_mtl_model()
    optimizer = tf.keras.optimizers.Adam(learning_rate=LR)
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()

    # Metrics
    train_acc_f = tf.keras.metrics.SparseCategoricalAccuracy()
    train_acc_c = tf.keras.metrics.SparseCategoricalAccuracy()
    val_acc_f = tf.keras.metrics.SparseCategoricalAccuracy()
    val_acc_c = tf.keras.metrics.SparseCategoricalAccuracy()

    history = []

    @tf.function
    def train_step(images, labels_f, labels_c):
        with tf.GradientTape() as tape:
            pred_f, pred_c = model(images, training=True)
            loss_f = loss_fn(labels_f, pred_f)
            loss_c = loss_fn(labels_c, pred_c)
            total_loss = loss_f + loss_c
        
        gradients = tape.gradient(total_loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        
        train_acc_f.update_state(labels_f, pred_f)
        train_acc_c.update_state(labels_c, pred_c)
        return loss_f, loss_c

    print("Starting Baseline Training...")
    for epoch in range(EPOCHS):
        # Reset metrics
        train_acc_f.reset_state()
        train_acc_c.reset_state()
        val_acc_f.reset_state()
        val_acc_c.reset_state()

        # Train loop
        epoch_loss_f = 0
        epoch_loss_c = 0
        steps = 0
        for images, (labels_f, labels_c) in train_ds:
            lf, lc = train_step(images, labels_f, labels_c)
            epoch_loss_f += lf
            epoch_loss_c += lc
            steps += 1
        
        # Validation
        for images, (labels_f, labels_c) in test_ds:
            pred_f, pred_c = model(images, training=False)
            val_acc_f.update_state(labels_f, pred_f)
            val_acc_c.update_state(labels_c, pred_c)

        metrics = {
            'epoch': epoch + 1,
            'train_loss_fine': (epoch_loss_f / steps).numpy(),
            'train_loss_coarse': (epoch_loss_c / steps).numpy(),
            'train_acc_fine': train_acc_f.result().numpy(),
            'train_acc_coarse': train_acc_c.result().numpy(),
            'val_acc_fine': val_acc_f.result().numpy(),
            'val_acc_coarse': val_acc_c.result().numpy()
        }
        history.append(metrics)
        print(f"Epoch {epoch+1}: Val Fine Acc: {metrics['val_acc_fine']:.4f}, Val Coarse Acc: {metrics['val_acc_coarse']:.4f}")

    # Save metrics
    df = pd.DataFrame(history)
    df.to_csv(os.path.join(RESULTS_DIR, 'baseline_metrics.csv'), index=False)
    
    # Save model for later UMAP
    model.save(os.path.join(RESULTS_DIR, 'baseline_model.keras'))
    
    print("Baseline training complete. Metrics saved to results/baseline_metrics.csv")
    return metrics

if __name__ == "__main__":
    train_baseline()
