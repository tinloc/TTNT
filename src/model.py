"""
Deep Learning model for product recognition
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np


class ProductRecognitionModel:
    """Build and train product recognition model"""
    
    def __init__(self, input_shape=(224, 224, 3), num_classes=10):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        
    def build_model(self, use_pretrained=True):
        """Build CNN model"""
        if use_pretrained:
            # Transfer learning with MobileNetV2
            base_model = keras.applications.MobileNetV2(
                input_shape=self.input_shape,
                include_top=False,
                weights='imagenet'
            )
            base_model.trainable = False
            
            model = keras.Sequential([
                base_model,
                layers.GlobalAveragePooling2D(),
                layers.Dense(256, activation='relu'),
                layers.Dropout(0.3),
                layers.Dense(128, activation='relu'),
                layers.Dropout(0.2),
                layers.Dense(self.num_classes, activation='softmax')
            ])
        else:
            # Custom CNN
            model = keras.Sequential([
                layers.Conv2D(32, (3, 3), activation='relu', 
                            input_shape=self.input_shape),
                layers.MaxPooling2D((2, 2)),
                layers.Conv2D(64, (3, 3), activation='relu'),
                layers.MaxPooling2D((2, 2)),
                layers.Conv2D(128, (3, 3), activation='relu'),
                layers.MaxPooling2D((2, 2)),
                layers.Flatten(),
                layers.Dense(256, activation='relu'),
                layers.Dropout(0.5),
                layers.Dense(self.num_classes, activation='softmax')
            ])
        
        self.model = model
        return model
    
    def compile_model(self, learning_rate=0.001):
        """Compile model"""
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        self.model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
    
    def train(self, X_train, y_train, epochs=10, batch_size=32,
              validation_split=0.2):
        """Train model"""
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=1
        )
        return history
    
    def evaluate(self, X_test, y_test):
        """Evaluate model"""
        results = self.model.evaluate(X_test, y_test, verbose=0)
        return {'loss': results[0], 'accuracy': results[1]}
    
    def predict(self, X):
        """Make predictions"""
        return self.model.predict(X)
    
    def save(self, filepath):
        """Save model"""
        self.model.save(filepath)
    
    def load(self, filepath):
        """Load model"""
        self.model = keras.models.load_model(filepath)


if __name__ == "__main__":
    model_builder = ProductRecognitionModel(num_classes=5)
    model = model_builder.build_model(use_pretrained=True)
    model.summary()
