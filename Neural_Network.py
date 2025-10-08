import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
#  Create a folder for saving plots if it doesn’t exist
plot_dir = "training_plots"
os.makedirs(plot_dir, exist_ok=True)
df = pd.read_csv("SeoulBikeData.csv", encoding='latin1')  # encoding to handle special chars
def plot_history(history, filename=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot accuracy
    ax1.plot(history.history['accuracy'], label='Train Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax1.set_title('Accuracy')
    ax1.legend()
    
    # Plot loss
    ax2.plot(history.history['loss'], label='Train Loss')
    ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.set_title('Loss')
    ax2.legend()
    
    plt.tight_layout()
    
    if filename:
        plt.savefig(filename)
        print(f"Plot saved: {filename}")
    plt.close(fig)  # Free memory


import tensorflow as tf

from sklearn.model_selection import train_test_split

def train_model(x_train, y_train, num_nodes, dropout_prob, lr, batchsize, epochs):
    # Split data into training and validation sets
    x_train_split, x_valid, y_train_split, y_valid = train_test_split(
        x_train, y_train, test_size=0.2, random_state=42
    )
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(num_nodes, activation='relu', input_shape=(x_train.shape[1],)),
        tf.keras.layers.Dropout(dropout_prob),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    history = model.fit(
        x_train_split, y_train_split,
        validation_data=(x_valid, y_valid),
        epochs=epochs,
        batch_size=batchsize,
        verbose=0
    )
    return model, history


import numpy as np
# Split data into train and test sets
x, y = np.random.rand(100, 20), np.random.randint(0, 2, size=(100,))
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

least_val_loss = float('inf')
least_loss_model = None
epochs = 100
lr = 0.001  # Add learning rate definition
batchsize = 32  # Add batch size definition

for num_nodes in [32, 64, 128]:
    for dropout_prob in [0, 0.2]:
        # Evaluate validation loss
        # Use the same validation split as in train_model
        from sklearn.model_selection import train_test_split
        _, x_valid_eval, _, y_valid_eval = train_test_split(
            x_train, y_train, test_size=0.2, random_state=42
        )
        # Train model
        print(f"\n🔹 Training with num_nodes={num_nodes}, dropout_prob={dropout_prob}, lr={lr}, batchsize={batchsize}")
        model, history = train_model(x_train, y_train, num_nodes, dropout_prob, lr, batchsize, epochs)
        # Evaluate validation loss
        val_loss = model.evaluate(x_valid_eval, y_valid_eval, verbose=0)[0]
        # ✅ Save plot to folder
        filename = os.path.join(
            plot_dir,
            f"plot_nodes{num_nodes}_drop{dropout_prob}_lr{lr}_batch{batchsize}.png"
        )
        plot_history(history, filename)
        # Track best model
        if val_loss < least_val_loss:
            least_val_loss = val_loss
            least_loss_model = model
            print(f"New best model found with val_loss={least_val_loss:.4f}")

        y_pred = least_loss_model.predict(x_train)
        y_pred= (y_pred > 0.5).astype(int) #` Convert probabilities to binary labels`
        df= pd.DataFrame(y_pred)
        print(df)
from sklearn.metrics import classification_report
# Use the best model to predict on the test set
y_pred_test = least_loss_model.predict(x_test)
y_pred_test = (y_pred_test > 0.5).astype(int)
print(classification_report(y_test, y_pred_test))




