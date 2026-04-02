import tensorflow as tf
from tensorflow.keras import layers, models

print("STARTING...")

model = models.Sequential([
    layers.Input(shape=(224,224,3)),
    layers.Conv2D(16, (3,3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(1, activation='sigmoid')
])

print("MODEL CREATED")

model.compile(optimizer='adam', loss='binary_crossentropy')

print("MODEL COMPILED")

model.save("model.h5")

print("MODEL SAVED SUCCESSFULLY")