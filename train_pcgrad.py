import tensorflow as tf
import pandas as pd
import numpy as np
import os
from data_loader import get_mnist_data, create_dataset
from model import build_mtl_model

def pcgrad_project(grad_a, grad_b):
    """Applies PCGrad projection to two lists of gradient tensors."""
    dot_product = tf.reduce_sum([tf.reduce_sum(ga * gb) for ga, gb in zip(grad_a, grad_b)])
    
    if dot_product < 0:
        # Conflict detected
        norm_b_sq = tf.reduce_sum([tf.reduce_sum(gb * gb) for gb in grad_b]) + 1e-8
        proj_a = [ga - (tf.reduce_sum(ga * gb) / norm_b_sq) * gb for ga, gb in zip(grad_a, grad_b)]
        
        norm_a_sq = tf.reduce_sum([tf.reduce_sum(ga * ga) for ga in grad_a]) + 1e-8
        proj_b = [gb - (tf.reduce_sum(gb * ga) / norm_a_sq) * ga for gb, ga in zip(grad_b, grad_a)]
        
        return proj_a, proj_b
    return grad_a, grad_b

def train_pcgrad():
    RESULTS_DIR = 'results'
    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR)

    # Hyperparameters
    BATCH_SIZE = 64
    EPOCHS = 3
    LR = 0.001
    SUBSET = 0.1

    # Data
    (x_train, y_train_f, y_train_c), (x_test, y_test_f, y_test_c) = get_mnist_data(subset_fraction=SUBSET)
    train_ds = create_dataset(x_train, y_train_f, y_train_c, batch_size=BATCH_SIZE)
    test_ds = create_dataset(x_test, y_test_f, y_test_c, batch_size=BATCH_SIZE, training=False)

    # Model
    model, backbone = build_mtl_model()
    # We need to access head variables separately
    head_a_vars = [v for v in model.trainable_variables if 'task_fine' in v.name or 'dense' in v.name and 'backbone' not in v.name]
    # Actually, easier to use layer names or structured access
    backbone_vars = backbone.trainable_variables
    
    # Correct way to get head vars:
    head_a_vars = model.get_layer('dense').trainable_variables + model.get_layer('task_fine').trainable_variables
    head_b_vars = model.get_layer('dense_1').trainable_variables + model.get_layer('task_coarse').trainable_variables
    
    optimizer = tf.keras.optimizers.Adam(learning_rate=LR)
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()

    # Metrics
    train_acc_f = tf.keras.metrics.SparseCategoricalAccuracy()
    train_acc_c = tf.keras.metrics.SparseCategoricalAccuracy()
    val_acc_f = tf.keras.metrics.SparseCategoricalAccuracy()
    val_acc_c = tf.keras.metrics.SparseCategoricalAccuracy()

    history = []
    conflict_history = []
    global_step = 0

    @tf.function
    def train_step(images, labels_f, labels_c):
        with tf.GradientTape(persistent=True) as tape:
            pred_f, pred_c = model(images, training=True)
            loss_f = loss_fn(labels_f, pred_f)
            loss_c = loss_fn(labels_c, pred_c)
        
        # Calculate gradients for each task separately for shared backbone
        grads_a_backbone = tape.gradient(loss_f, backbone_vars)
        grads_b_backbone = tape.gradient(loss_c, backbone_vars)
        
        # Gradients for heads
        grads_head_a = tape.gradient(loss_f, head_a_vars)
        grads_head_b = tape.gradient(loss_c, head_b_vars)
        
        del tape # Free tape
        
        # Conflict Detection (only on backbone)
        flat_a = tf.concat([tf.reshape(g, [-1]) for g in grads_a_backbone], axis=0)
        flat_b = tf.concat([tf.reshape(g, [-1]) for g in grads_b_backbone], axis=0)
        dot_product = tf.reduce_sum(flat_a * flat_b)
        cosine_sim = dot_product / (tf.norm(flat_a) * tf.norm(flat_b) + 1e-8)
        
        # PCGrad Projection
        proj_a, proj_b = pcgrad_project(grads_a_backbone, grads_b_backbone)
        
        # Final gradients
        final_grads_backbone = [pa + pb for pa, pb in zip(proj_a, proj_b)]
        
        all_grads = final_grads_backbone + grads_head_a + grads_head_b
        all_vars = backbone_vars + head_a_vars + head_b_vars
        
        optimizer.apply_gradients(zip(all_grads, all_vars))
        
        train_acc_f.update_state(labels_f, pred_f)
        train_acc_c.update_state(labels_c, pred_c)
        
        return loss_f, loss_c, cosine_sim

    print("Starting PCGrad Training...")
    for epoch in range(EPOCHS):
        train_acc_f.reset_state()
        train_acc_c.reset_state()
        val_acc_f.reset_state()
        val_acc_c.reset_state()

        epoch_loss_f = 0
        epoch_loss_c = 0
        steps = 0
        for images, (labels_f, labels_c) in train_ds:
            lf, lc, sim = train_step(images, labels_f, labels_c)
            epoch_loss_f += lf
            epoch_loss_c += lc
            steps += 1
            global_step += 1
            conflict_history.append({'step': global_step, 'cosine_similarity': sim.numpy()})
        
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
    pd.DataFrame(history).to_csv(os.path.join(RESULTS_DIR, 'pcgrad_metrics.csv'), index=False)
    pd.DataFrame(conflict_history).to_csv(os.path.join(RESULTS_DIR, 'gradient_conflict.csv'), index=False)
    
    # Save model for later UMAP
    model.save(os.path.join(RESULTS_DIR, 'pcgrad_model.keras'))
    
    # Generate final_metrics.json
    baseline_metrics = pd.read_csv(os.path.join(RESULTS_DIR, 'baseline_metrics.csv')).iloc[-1]
    pcgrad_metrics = history[-1]
    
    final_json = {
        "baseline": {
            "task_digit": {
                "accuracy": float(baseline_metrics['val_acc_fine'])
            },
            "task_parity": {
                "accuracy": float(baseline_metrics['val_acc_coarse'])
            }
        },
        "pcgrad": {
            "task_digit": {
                "accuracy": float(pcgrad_metrics['val_acc_fine'])
            },
            "task_parity": {
                "accuracy": float(pcgrad_metrics['val_acc_coarse'])
            }
        }
    }
    import json
    with open(os.path.join(RESULTS_DIR, 'final_metrics.json'), 'w') as f:
        json.dump(final_json, f, indent=2)

    print("PCGrad training complete. Metrics saved.")

if __name__ == "__main__":
    train_pcgrad()
