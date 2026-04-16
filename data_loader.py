import tensorflow as tf
import numpy as np

def get_mnist_data(subset_fraction=None):
    """Loads MNIST and prepares digit and parity labels."""
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    
    # Task A: Digit (0-9)
    y_train_fine = y_train.astype('int32')
    y_test_fine = y_test.astype('int32')
    
    # Task B: Parity (Even=0, Odd=1)
    y_train_coarse = (y_train % 2).astype('int32')
    y_test_coarse = (y_test % 2).astype('int32')

    if subset_fraction:
        train_size = int(len(x_train) * subset_fraction)
        test_size = int(len(x_test) * subset_fraction)
        x_train, y_train_fine, y_train_coarse = x_train[:train_size], y_train_fine[:train_size], y_train_coarse[:train_size]
        x_test, y_test_fine, y_test_coarse = x_test[:test_size], y_test_fine[:test_size], y_test_coarse[:test_size]

    # Normalize images
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    
    # Expand dims for CNN
    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)

    return (x_train, y_train_fine, y_train_coarse), (x_test, y_test_fine, y_test_coarse)

def create_dataset(x, y_fine, y_coarse, batch_size=64, training=True):
    """Creates a tf.data.Dataset with two labels."""
    dataset = tf.data.Dataset.from_tensor_slices((x, (y_fine, y_coarse)))
    if training:
        dataset = dataset.shuffle(10000)
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset

if __name__ == "__main__":
    (x_train, y_train_f, y_train_c), (x_test, y_test_f, y_test_c) = get_mnist_data(subset_fraction=0.1)
    print(f"Train shapes: {x_train.shape}, {y_train_f.shape}, {y_train_c.shape}")
    ds = create_dataset(x_train, y_train_f, y_train_c)
    for x, (y_f, y_c) in ds.take(1):
        print(f"Batch shapes: x={x.shape}, y_fine={y_f.shape}, y_coarse={y_c.shape}")
