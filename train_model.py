import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt

tf.get_logger().setLevel('ERROR')

import absl.logging
absl.logging.set_verbosity(absl.logging.ERROR)

# Load dataset
dataset, info = tfds.load("imdb_reviews", with_info=True, as_supervised=True)

train_data = dataset["train"]
test_data = dataset["test"]

# Shuffle and batch
train_data = train_data.shuffle(10000).batch(32)
test_data = test_data.batch(32)

# Text vectorization layer
vectorize_layer = tf.keras.layers.TextVectorization(
    max_tokens=10000,
    output_sequence_length=250
)

# Adapt vocabulary
train_text = train_data.map(lambda text, label: text)
vectorize_layer.adapt(train_text)

# Build model
model = tf.keras.Sequential([
    vectorize_layer,
    tf.keras.layers.Embedding(20000, 16, mask_zero=True),
    tf.keras.layers.GlobalAveragePooling1D(),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

# Compile model
model.compile(
    loss="binary_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

# Train
history = model.fit(
    train_data,
    validation_data=test_data,
    epochs=5
)


def predict_sentiment(text):
    prediction = model.predict(tf.constant([text]))[0][0]


    sentiment = "Positive" if prediction > 0.5 else "Negative"
    confidence = prediction if prediction > 0.5 else (1 - prediction)

    print(f"Text: {text}")
    print(f"Sentiment: {sentiment}")
    print(f"Confidence: {confidence:.2%}")

# Plot Accuracy
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend(['Train', 'Validation'])
plt.show()

# Plot Loss
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend(['Train', 'Validation'])
plt.show()

# Save model
model.save("sentiment_model.h5")

# Test predictions
predict_sentiment("Movie is good")
predict_sentiment("Worst movie ever, waste of time")