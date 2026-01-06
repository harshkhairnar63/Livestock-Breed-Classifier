"""
Training script for Livestock Breed Classification model
This script handles the complete training pipeline including data preparation,
model training, validation, and saving the trained model.
"""

import os
import argparse
import logging
from datetime import datetime
from typing import Dict, Any

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

# Import our custom modules
from models.cnn_model import LivestockBreedClassifier, BREED_CLASSES, create_model
from backend.data_preprocessing import prepare_dataset, create_sample_dataset_structure

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class ModelTrainer:
    """Handles the complete model training process"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.model_classifier = None
        self.dataset_info = None
        self.history = None
        self.model_save_path = config.get('model_save_path', 'models/trained_model.h5')
        self.weights_save_path = config.get('weights_save_path', 'models/model_weights.h5')
        
        # Create directories if they don't exist
        os.makedirs(os.path.dirname(self.model_save_path), exist_ok=True)
        os.makedirs('logs', exist_ok=True)
        os.makedirs('plots', exist_ok=True)
    
    def prepare_data(self):
        """Prepare dataset for training"""
        logger.info("Preparing dataset...")
        
        dataset_path = self.config['dataset_path']
        
        # Check if dataset exists
        if not os.path.exists(dataset_path):
            logger.warning(f"Dataset path {dataset_path} does not exist. Creating sample structure...")
            create_sample_dataset_structure('.', BREED_CLASSES)
            logger.error("Please add your images to the dataset folders and run again.")
            return False
        
        # Prepare dataset
        self.dataset_info = prepare_dataset(
            dataset_path=dataset_path,
            test_size=self.config.get('test_size', 0.2),
            val_size=self.config.get('val_size', 0.1),
            batch_size=self.config.get('batch_size', 32),
            target_size=tuple(self.config.get('input_shape', [224, 224]))[:2]
        )
        
        if self.dataset_info is None:
            logger.error("Failed to prepare dataset. Please check your data.")
            return False
        
        logger.info(f"Dataset prepared successfully with {self.dataset_info['num_classes']} classes")
        return True
    
    def create_model(self):
        """Create and compile the model"""
        logger.info("Creating model...")
        
        input_shape = tuple(self.config.get('input_shape', [224, 224, 3]))
        num_classes = self.dataset_info['num_classes'] if self.dataset_info else len(BREED_CLASSES)
        
        self.model_classifier = LivestockBreedClassifier(
            num_classes=num_classes,
            input_shape=input_shape
        )
        
        model_type = self.config.get('model_type', 'transfer_learning')
        
        if model_type == 'transfer_learning':
            base_model = self.config.get('base_model', 'ResNet50')
            self.model_classifier.get_transfer_learning_model(base_model)
            logger.info(f"Created transfer learning model using {base_model}")
        else:
            self.model_classifier.build_model()
            logger.info("Created custom CNN model")
        
        # Compile model
        learning_rate = self.config.get('learning_rate', 0.001)
        self.model_classifier.compile_model(learning_rate=learning_rate)
        
        # Display model summary
        logger.info("Model architecture:")
        self.model_classifier.get_model_summary()
    
    def setup_callbacks(self):
        """Setup training callbacks"""
        callbacks = []
        
        # Model checkpoint
        checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
            filepath=self.weights_save_path,
            monitor='val_accuracy',
            save_best_only=True,
            save_weights_only=True,
            verbose=1
        )
        callbacks.append(checkpoint_callback)
        
        # Early stopping
        if self.config.get('early_stopping', True):
            early_stopping = tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=self.config.get('patience', 10),
                restore_best_weights=True,
                verbose=1
            )
            callbacks.append(early_stopping)
        
        # Learning rate reduction
        if self.config.get('reduce_lr', True):
            reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.2,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
            callbacks.append(reduce_lr)
        
        # TensorBoard logging
        if self.config.get('tensorboard', True):
            log_dir = f"logs/training_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            tensorboard = tf.keras.callbacks.TensorBoard(
                log_dir=log_dir,
                histogram_freq=1,
                write_graph=True
            )
            callbacks.append(tensorboard)
            logger.info(f"TensorBoard logs will be saved to {log_dir}")
        
        return callbacks
    
    def train_model(self):
        """Train the model"""
        logger.info("Starting model training...")
        
        if not self.dataset_info:
            logger.error("Dataset not prepared. Please run prepare_data() first.")
            return False
        
        callbacks = self.setup_callbacks()
        
        # Training parameters
        epochs = self.config.get('epochs', 50)
        
        # Train the model
        self.history = self.model_classifier.model.fit(
            self.dataset_info['train_generator'],
            steps_per_epoch=len(self.dataset_info['train_generator']),
            validation_data=self.dataset_info['val_generator'],
            validation_steps=len(self.dataset_info['val_generator']),
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        logger.info("Training completed!")
        return True
    
    def fine_tune_model(self):
        """Fine-tune the model with unfrozen layers"""
        if self.config.get('fine_tuning', False) and hasattr(self.model_classifier.model, 'layers'):
            logger.info("Starting fine-tuning...")
            
            # Unfreeze some layers for fine-tuning
            self.model_classifier.unfreeze_layers(num_layers=50)
            
            # Recompile with lower learning rate
            self.model_classifier.compile_model(learning_rate=self.config.get('fine_tune_lr', 0.0001))
            
            # Fine-tune for fewer epochs
            fine_tune_epochs = self.config.get('fine_tune_epochs', 10)
            
            callbacks = self.setup_callbacks()
            
            # Continue training
            history_fine = self.model_classifier.model.fit(
                self.dataset_info['train_generator'],
                steps_per_epoch=len(self.dataset_info['train_generator']),
                validation_data=self.dataset_info['val_generator'],
                validation_steps=len(self.dataset_info['val_generator']),
                epochs=fine_tune_epochs,
                callbacks=callbacks,
                verbose=1
            )
            
            # Combine training histories
            if self.history:
                for key in self.history.history.keys():
                    if key in history_fine.history:
                        self.history.history[key].extend(history_fine.history[key])
            
            logger.info("Fine-tuning completed!")
    
    def evaluate_model(self):
        """Evaluate the trained model"""
        logger.info("Evaluating model...")
        
        if not self.dataset_info:
            logger.error("Dataset not available for evaluation.")
            return
        
        # Evaluate on test set
        test_loss, test_accuracy = self.model_classifier.model.evaluate(
            self.dataset_info['test_generator'],
            steps=len(self.dataset_info['test_generator']),
            verbose=1
        )
        
        logger.info(f"Test Loss: {test_loss:.4f}")
        logger.info(f"Test Accuracy: {test_accuracy:.4f}")
        
        # Generate predictions for detailed metrics
        y_true = []
        y_pred = []
        
        for i in range(len(self.dataset_info['test_generator'])):
            x_batch, y_batch = self.dataset_info['test_generator'][i]
            pred_batch = self.model_classifier.model.predict(x_batch, verbose=0)
            
            y_true.extend(np.argmax(y_batch, axis=1))
            y_pred.extend(np.argmax(pred_batch, axis=1))
        
        # Classification report
        class_names = self.dataset_info['class_names']
        report = classification_report(
            y_true, y_pred, 
            target_names=class_names, 
            output_dict=True
        )
        
        logger.info("Classification Report:")
        logger.info(classification_report(y_true, y_pred, target_names=class_names))
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Save confusion matrix plot
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig('plots/confusion_matrix.png', dpi=300, bbox_inches='tight')
        logger.info("Confusion matrix saved to plots/confusion_matrix.png")
        
        return {
            'test_loss': test_loss,
            'test_accuracy': test_accuracy,
            'classification_report': report,
            'confusion_matrix': cm
        }
    
    def save_training_plots(self):
        """Save training history plots"""
        if not self.history:
            logger.warning("No training history available for plotting.")
            return
        
        # Plot training history
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        
        # Loss
        axes[0, 1].plot(self.history.history['loss'], label='Training Loss')
        axes[0, 1].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        
        # Top-3 Accuracy (if available)
        if 'top_3_accuracy' in self.history.history:
            axes[1, 0].plot(self.history.history['top_3_accuracy'], label='Training Top-3 Accuracy')
            axes[1, 0].plot(self.history.history['val_top_3_accuracy'], label='Validation Top-3 Accuracy')
            axes[1, 0].set_title('Model Top-3 Accuracy')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Top-3 Accuracy')
            axes[1, 0].legend()
        
        # Learning rate (if available)
        if 'lr' in self.history.history:
            axes[1, 1].plot(self.history.history['lr'], label='Learning Rate')
            axes[1, 1].set_title('Learning Rate Schedule')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].set_yscale('log')
            axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig('plots/training_history.png', dpi=300, bbox_inches='tight')
        logger.info("Training plots saved to plots/training_history.png")
    
    def save_model(self):
        """Save the trained model"""
        logger.info(f"Saving model to {self.model_save_path}...")
        
        try:
            self.model_classifier.save_model(self.model_save_path)
            logger.info("Model saved successfully!")
        except Exception as e:
            logger.error(f"Error saving model: {str(e)}")
            return False
        
        return True
    
    def run_training_pipeline(self):
        """Run the complete training pipeline"""
        logger.info("Starting training pipeline...")
        
        # Prepare data
        if not self.prepare_data():
            return False
        
        # Create model
        self.create_model()
        
        # Train model
        if not self.train_model():
            return False
        
        # Fine-tune if requested
        self.fine_tune_model()
        
        # Save model
        if not self.save_model():
            return False
        
        # Evaluate model
        evaluation_results = self.evaluate_model()
        
        # Save plots
        self.save_training_plots()
        
        logger.info("Training pipeline completed successfully!")
        
        return evaluation_results

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Train Livestock Breed Classification Model')
    
    parser.add_argument('--dataset-path', type=str, default='datasets/raw',
                       help='Path to dataset directory')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--learning-rate', type=float, default=0.001,
                       help='Initial learning rate')
    parser.add_argument('--model-type', type=str, default='transfer_learning',
                       choices=['custom', 'transfer_learning'],
                       help='Type of model to train')
    parser.add_argument('--base-model', type=str, default='ResNet50',
                       choices=['ResNet50', 'EfficientNetB0'],
                       help='Base model for transfer learning')
    parser.add_argument('--fine-tuning', action='store_true',
                       help='Enable fine-tuning')
    parser.add_argument('--fine-tune-epochs', type=int, default=10,
                       help='Number of fine-tuning epochs')
    parser.add_argument('--input-size', type=int, default=224,
                       help='Input image size (square)')
    
    return parser.parse_args()

if __name__ == "__main__":
    # Parse arguments
    args = parse_arguments()
    
    # Configuration
    config = {
        'dataset_path': args.dataset_path,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'model_type': args.model_type,
        'base_model': args.base_model,
        'fine_tuning': args.fine_tuning,
        'fine_tune_epochs': args.fine_tune_epochs,
        'fine_tune_lr': args.learning_rate * 0.1,
        'input_shape': [args.input_size, args.input_size, 3],
        'test_size': 0.2,
        'val_size': 0.1,
        'early_stopping': True,
        'patience': 10,
        'reduce_lr': True,
        'tensorboard': True,
        'model_save_path': 'models/trained_model.h5',
        'weights_save_path': 'models/model_weights.h5'
    }
    
    logger.info("Training Configuration:")
    for key, value in config.items():
        logger.info(f"  {key}: {value}")
    
    # Create trainer and run pipeline
    trainer = ModelTrainer(config)
    results = trainer.run_training_pipeline()
    
    if results:
        logger.info("\n=== FINAL RESULTS ===")
        logger.info(f"Test Accuracy: {results['test_accuracy']:.4f}")
        logger.info(f"Test Loss: {results['test_loss']:.4f}")
        logger.info("Training completed successfully!")
    else:
        logger.error("Training failed!")
        exit(1)
