#!/usr/bin/env python3
"""
Create a mock model file for demonstration purposes
This creates a simple file that the Flask app can load as a placeholder
"""

import os
import json
import pickle

# Define breed classes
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

def create_mock_model():
    """Create a mock model structure for demonstration"""
    
    print("Creating mock model structure...")
    
    # Create models directory
    os.makedirs('models', exist_ok=True)
    
    # Create a simple mock model metadata file
    model_metadata = {
        "num_classes": len(BREED_CLASSES),
        "breed_classes": BREED_CLASSES,
        "input_shape": [224, 224, 3],
        "model_type": "demo_mock",
        "created": "2024-09-13",
        "version": "1.0.0"
    }
    
    # Save metadata
    with open('models/model_metadata.json', 'w') as f:
        json.dump(model_metadata, f, indent=2)
    
    print(f"Created mock model metadata at: models/model_metadata.json")
    print(f"Number of classes: {len(BREED_CLASSES)}")
    print("Breed classes:", BREED_CLASSES)
    
    return model_metadata

if __name__ == "__main__":
    metadata = create_mock_model()
    print("\nMock model creation completed!")
    print("Note: This is a demonstration setup. The Flask app will use mock predictions.")
    print("You can now run: python backend/app.py")