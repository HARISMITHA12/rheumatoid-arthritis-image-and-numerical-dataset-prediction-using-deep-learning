# train_model.py

import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

# Paths to dataset
base_dir = '../dataset'
train_dir = os.path.join(base_dir, 'train')
validation_dir = os.path.join(base_dir, 'validation')
test_dir = os.path.join(base_dir, 'test')

# Image settings
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 15

# Data preparation
train_gen = ImageDataGenerator(rescale=1./255, rotation_range=10, zoom_range=0.1).flow_from_directory(
    train_dir, target_size=IMG_SIZE, class_mode='binary', batch_size=BATCH_SIZE)

validation_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
    validation_dir, target_size=IMG_SIZE, class_mode='binary', batch_size=BATCH_SIZE)

test_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
    test_dir, target_size=IMG_SIZE, class_mode='binary', batch_size=1, shuffle=False)

# Load pretrained MobileNetV2
base_model = MobileNetV2(input_shape=(*IMG_SIZE, 3), include_top=False, weights='imagenet')
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
output = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Callbacks
checkpoint = ModelCheckpoint('cnn_model.h5', monitor='val_accuracy', save_best_only=True, mode='max', verbose=1)
early_stop = EarlyStopping(monitor='val_accuracy', patience=5, mode='max', verbose=1)

# Train model
history = model.fit(train_gen,
                    validation_data=validation_gen,
                    epochs=EPOCHS,
                    callbacks=[checkpoint, early_stop]
                    )

# Load best model & evaluate on test set
model.load_weights('cnn_model.h5')
loss, acc = model.evaluate(test_gen)
print(f"✅ Test Accuracy: {acc*100:.2f}%")
#✅ Print final training and validation accuracy
final_train_acc = history.history['accuracy'][-1]
final_val_acc = history.history['val_accuracy'][-1]
print(f"\n📊 Final Training Accuracy: {final_train_acc * 100:.2f}%")
print(f"📊 Final Validation Accuracy: {final_val_acc * 100:.2f}%")
