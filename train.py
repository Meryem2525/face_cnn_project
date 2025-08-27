import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models

# Dataset klasörü
train_dir = "dataset"   

# Görüntü boyutları ve batch size
img_height, img_width = 224, 224
batch_size = 8

# Data augmentation ve validation split
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    validation_split=0.2  # %80 train, %20 validation
)

# Training verisi
train_generator = datagen.flow_from_directory(
    train_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    subset='training'
)

# Validation verisi
val_generator = datagen.flow_from_directory(
    train_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation'
)

# Sınıf sayısı
num_classes = len(train_generator.class_indices)
print("Sınıflar:", train_generator.class_indices)

# Pre-trained model (VGG16)
base_model = VGG16(weights="imagenet", include_top=False, input_shape=(224,224,3))

# Önceki katmanları dondur
for layer in base_model.layers:
    layer.trainable = False

# Yeni katmanlar ekle
x = layers.Flatten()(base_model.output)
x = layers.Dense(256, activation='relu')(x)
x = layers.Dropout(0.5)(x)
output = layers.Dense(num_classes, activation='softmax')(x)

model = models.Model(inputs=base_model.input, outputs=output)

# Modeli derle daha iyi öğrenmemizi sağlar
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Modeli eğit
history = model.fit(
    train_generator,
    epochs=10,  # veri sayısına göre artırabilirsin
    validation_data=val_generator
)

model.save("face_model.h5")
print("✅ Model kaydedildi")
