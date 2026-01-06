#!/usr/bin/env python3
"""
Create a demo model for the Livestock Breed Classifier
This script creates a simple pre-trained model for demonstration purposes
"""

import os
import sys
import numpy as np

# Define breed classes directly to avoid import issues
BREED_CLASSES = [
    # Buffalo breeds
    "Murrah Buffalo",
    "Nili-Ravi Buffalo", 
    "Surti Buffalo",
    "Jaffarabadi Buffalo",
    "Mehsana Buffalo",
    "Nagpuri Buffalo",
    
    # Cattle breeds
    "Holstein Friesian",
    "Jersey",
    "Gir",
    "Sahiwal",
    "Red Sindhi",
    "Tharparkar",
    "Kankrej",
    "Ongole",
    "Haryana",
    "Deoni"
]

# Import TensorFlow after numpy compatibility fix
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Disable oneDNN for consistency
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

def create_demo_model():
    """Create a simple demo model for testing purposes"""
    
    print("Creating demo model for Livestock Breed Classifier...")
    print(f"Number of classes: {len(BREED_CLASSES)}")
    
    # Create a simple model architecture
    num_classes = len(BREED_CLASSES)
    input_shape = (224, 224, 3)
    
    # Create a lightweight model
    model = keras.Sequential([
        # Input layer
        layers.Input(shape=input_shape),
        
        # Rescaling layer
        layers.Rescaling(1./255),
        
        # Simple CNN architecture for demo
        layers.Conv2D(32, 3, activation='relu'),
        layers.MaxPooling2D(2),
        layers.Conv2D(64, 3, activation='relu'),
        layers.MaxPooling2D(2),
        layers.Conv2D(128, 3, activation='relu'),
        layers.GlobalAveragePooling2D(),
        
        # Dense layers
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    # Compile the model
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Print model summary
    print("Model architecture:")
    model.summary()
    
    # Create some dummy training data for model to have realistic weights
    print("Initializing model with dummy data...")
    
    # Create dummy data
    dummy_x = np.random.random((10, 224, 224, 3))
    dummy_y = np.random.random((10, num_classes))
    
    # Train for one epoch with dummy data just to initialize weights properly
    model.fit(dummy_x, dummy_y, epochs=1, verbose=0)
    
    # Save the model
    model_path = os.path.join('models', 'trained_model.h5')
    os.makedirs('models', exist_ok=True)
    model.save(model_path)
    
    print(f"Demo model saved to: {model_path}")
    
    # Test the model
    test_input = np.random.random((1, 224, 224, 3))
    predictions = model.predict(test_input)
    predicted_class = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class]
    
    print(f"\nDemo prediction test:")
    print(f"Predicted class: {BREED_CLASSES[predicted_class]}")
    print(f"Confidence: {confidence:.3f}")
    
    return model

def test_model():
    """Test the saved model directly"""
    
    print("\nTesting saved model...")
    
    # Load the demo model
    model_path = os.path.join('models', 'trained_model.h5')
    if os.path.exists(model_path):
        model = keras.models.load_model(model_path)
        print(f"Loaded model from: {model_path}")
        
        # Test prediction
        test_image = np.random.random((1, 224, 224, 3))  # Add batch dimension
        predictions = model.predict(test_image)
        predicted_class = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class]
        
        print(f"Test prediction:")
        print(f"Predicted breed: {BREED_CLASSES[predicted_class]}")
        print(f"Confidence: {confidence:.3f}")
        print(f"All probabilities shape: {predictions.shape}")
        
    else:
        print("Model file not found!")

if __name__ == "__main__":
    # Create demo model
    model = create_demo_model()
    
    # Test the model
    test_model()
    
    print("\nDemo model creation completed successfully!")
    print("You can now run the Flask application with: python backend/app.py")
