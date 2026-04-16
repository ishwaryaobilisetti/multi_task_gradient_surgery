import tensorflow as tf
from tensorflow.keras import layers, Model

def build_mtl_model(input_shape=(28, 28, 1), num_fine=10, num_coarse=2):
    """Builds a multi-task model with a shared backbone and two heads."""
    inputs = layers.Input(shape=input_shape)

    # Shared Backbone
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.2)(x)

    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.4)(x)

    # Global Average Pooling to get shared representation
    shared_repr = layers.GlobalAveragePooling2D(name='shared_representation')(x)

    # Task A Head: Fine Classification
    head_a = layers.Dense(256, activation='relu')(shared_repr)
    head_a = layers.Dropout(0.5)(head_a)
    out_a = layers.Dense(num_fine, activation='softmax', name='task_fine')(head_a)

    # Task B Head: Coarse Classification
    head_b = layers.Dense(256, activation='relu')(shared_repr)
    head_b = layers.Dropout(0.5)(head_b)
    out_b = layers.Dense(num_coarse, activation='softmax', name='task_coarse')(head_b)

    # Create models for separate access if needed, or one combined model
    backbone = Model(inputs=inputs, outputs=shared_repr, name='backbone')
    full_model = Model(inputs=inputs, outputs=[out_a, out_b], name='full_mtl_model')

    return full_model, backbone

if __name__ == "__main__":
    model, backbone = build_mtl_model()
    model.summary()
