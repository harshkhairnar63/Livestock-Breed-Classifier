# Livestock Breed Classifier

An AI-powered web application for identifying buffalo and cattle breeds using Convolutional Neural Networks (CNN). This project provides both a REST API and a user-friendly web interface for breed classification from images.

## 🚀 Features

- **Deep Learning Model**: CNN-based architecture with transfer learning support (ResNet50, EfficientNetB0)
- **Web Interface**: Modern, responsive UI for image upload and breed prediction
- **REST API**: Complete API for integration with other applications
- **16 Breed Classes**: Supports 6 buffalo breeds and 10 cattle breeds
- **Real-time Predictions**: Fast inference with confidence scores
- **Model Training Pipeline**: Complete training workflow with data augmentation
- **Performance Metrics**: Comprehensive evaluation with confusion matrix and classification reports

## 📋 Supported Breeds

### Buffalo Breeds (6)
- Murrah Buffalo
- Nili-Ravi Buffalo  
- Surti Buffalo
- Jaffarabadi Buffalo
- Mehsana Buffalo
- Nagpuri Buffalo

### Cattle Breeds (10)
- Holstein Friesian
- Jersey
- Gir
- Sahiwal
- Red Sindhi
- Tharparkar
- Kankrej
- Ongole
- Haryana
- Deoni

## 🏗️ Project Structure

```
livestock-breed-classifier/
├── backend/
│   ├── app.py                  # Flask web server
│   └── data_preprocessing.py   # Data preprocessing pipeline
├── models/
│   └── cnn_model.py           # CNN model architecture
├── templates/
│   └── index.html             # Web interface template
├── static/
│   ├── css/
│   │   └── style.css          # Styling
│   ├── js/
│   │   └── script.js          # Frontend JavaScript
│   └── uploads/               # Uploaded images storage
├── datasets/
│   ├── raw/                   # Raw dataset images
│   └── processed/             # Processed dataset
├── logs/                      # Training logs
├── plots/                     # Training plots and metrics
├── train_model.py             # Training script
├── requirements.txt           # Python dependencies
├── .gitignore                # Git ignore file
└── README.md                  # This file
```

## ⚙️ Installation & Setup

### Prerequisites
- Python 3.8+
- pip (Python package manager)
- Git (optional, for cloning)

### 1. Clone the Repository
```bash
git clone <repository-url>
cd livestock-breed-classifier
```

### 2. Create Virtual Environment
```bash
# Windows
python -m venv venv
venv\\Scripts\\activate

# Linux/Mac
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Setup Dataset Structure
```bash
# Run this to create the dataset folder structure
python backend/data_preprocessing.py
```

This will create the following structure in `datasets/raw/`:
- Each breed will have its own folder
- Place your training images in the appropriate breed folders

## 🎯 Usage

### Running the Web Application

1. **Start the Flask Server**
```bash
python backend/app.py
```

2. **Access the Web Interface**
- Open your browser and navigate to `http://localhost:5000`
- Upload an image of a buffalo or cattle
- Click "Analyze Breed" to get predictions

### API Usage

The application provides several REST API endpoints:

#### Health Check
```bash
GET /api/health
```

#### Get Supported Breeds
```bash
GET /api/breeds
```

#### Predict Breed from Image
```bash
POST /api/predict
Content-Type: multipart/form-data

# Include image file in 'image' field
```

#### Get Model Information
```bash
GET /api/model/info
```

### Example API Response
```json
{
  "success": true,
  "timestamp": "2024-01-15T10:30:00.000Z",
  "filename": "20240115_103000_cow_image.jpg",
  "prediction": {
    "breed": "Holstein Friesian",
    "confidence": 0.8765,
    "percentage": "87.65%"
  },
  "top_predictions": [
    {
      "breed": "Holstein Friesian",
      "confidence": 0.8765,
      "percentage": "87.65%"
    },
    {
      "breed": "Jersey",
      "confidence": 0.0892,
      "percentage": "8.92%"
    },
    {
      "breed": "Gir",
      "confidence": 0.0234,
      "percentage": "2.34%"
    }
  ]
}
```

## 🏋️ Training Your Own Model

### 1. Prepare Dataset
- Organize images in `datasets/raw/breed_name/` folders
- Ensure good quality images with clear visibility of animals
- Recommended: 100+ images per breed for good performance

### 2. Train Model
```bash
# Basic training with default settings
python train_model.py

# Custom training parameters
python train_model.py --epochs 100 --batch-size 16 --learning-rate 0.0001

# Transfer learning with fine-tuning
python train_model.py --model-type transfer_learning --base-model ResNet50 --fine-tuning --fine-tune-epochs 20

# Custom CNN model
python train_model.py --model-type custom --epochs 75
```

### Training Parameters
- `--dataset-path`: Path to dataset directory (default: `datasets/raw`)
- `--epochs`: Number of training epochs (default: 50)
- `--batch-size`: Training batch size (default: 32)
- `--learning-rate`: Initial learning rate (default: 0.001)
- `--model-type`: Model architecture (`transfer_learning` or `custom`)
- `--base-model`: Base model for transfer learning (`ResNet50` or `EfficientNetB0`)
- `--fine-tuning`: Enable fine-tuning
- `--fine-tune-epochs`: Number of fine-tuning epochs (default: 10)
- `--input-size`: Input image size (default: 224)

### 3. Monitor Training
- View training logs in `training.log`
- TensorBoard logs saved in `logs/` directory
- Training plots saved in `plots/` directory
- Model saved as `models/trained_model.h5`

### 4. View Training Results
```bash
# View TensorBoard (optional)
tensorboard --logdir=logs
```

## 📊 Model Architecture

### Transfer Learning Model (Recommended)
- **Base Model**: ResNet50 or EfficientNetB0 (pre-trained on ImageNet)
- **Custom Head**: Global Average Pooling → Dense(512) → Dropout(0.5) → Dense(256) → Dropout(0.5) → Dense(num_classes)
- **Optimizer**: Adam with learning rate scheduling
- **Loss Function**: Categorical Crossentropy
- **Metrics**: Accuracy, Top-3 Accuracy

### Custom CNN Model
- **Architecture**: 5 Convolutional blocks with BatchNorm and Dropout
- **Features**: Data augmentation, Global Average Pooling
- **Regularization**: Dropout layers, Batch Normalization

## 🔧 Configuration

### Environment Variables
Create a `.env` file in the root directory:
```
FLASK_ENV=development
MODEL_PATH=models/trained_model.h5
UPLOAD_FOLDER=static/uploads
MAX_CONTENT_LENGTH=16777216  # 16MB
```

### Model Configuration
Edit the configuration in `train_model.py`:
- Input image size
- Batch size
- Learning rates
- Training epochs
- Model architecture

## 📈 Performance Optimization

### Image Preprocessing
- Images resized to 224×224 pixels
- Normalization using ImageNet statistics
- Data augmentation (rotation, flip, zoom, brightness)

### Model Optimization
- Transfer learning for faster convergence
- Early stopping to prevent overfitting
- Learning rate scheduling
- Model checkpointing

### Inference Optimization
- Efficient image preprocessing
- Batch prediction support
- Model caching

## 🧪 Testing

### Manual Testing
1. Start the application
2. Upload test images through the web interface
3. Verify predictions are reasonable

### API Testing
```bash
# Test API endpoints
curl -X GET http://localhost:5000/api/health
curl -X GET http://localhost:5000/api/breeds

# Test image prediction
curl -X POST -F "image=@test_image.jpg" http://localhost:5000/api/predict
```

## 🐛 Troubleshooting

### Common Issues

1. **Model not found error**
   - Train a model first using `python train_model.py`
   - Ensure `models/trained_model.h5` exists

2. **CUDA/GPU issues**
   - Install appropriate TensorFlow GPU version
   - Verify CUDA installation

3. **Memory errors during training**
   - Reduce batch size: `--batch-size 16`
   - Use smaller input size: `--input-size 192`

4. **Poor prediction accuracy**
   - Increase dataset size
   - Improve image quality
   - Try different model architectures
   - Increase training epochs

5. **File upload errors**
   - Check file size limit (16MB)
   - Verify supported formats: PNG, JPG, JPEG, GIF, BMP

### Error Logs
- Application logs: Console output
- Training logs: `training.log`
- Check browser console for frontend errors

## 🚀 Deployment

### Local Deployment
The application runs locally on `http://localhost:5000`

### Production Deployment
For production deployment, consider:

1. **Web Server**: Use Gunicorn or uWSGI
```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 backend.app:app
```

2. **Reverse Proxy**: Configure Nginx
3. **Environment**: Set `FLASK_ENV=production`
4. **Database**: Consider adding database for logging predictions
5. **Security**: Implement authentication if needed
6. **Monitoring**: Add application monitoring

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License. See LICENSE file for details.

## 🙏 Acknowledgments

- TensorFlow team for the deep learning framework
- Flask team for the web framework
- Contributors to pre-trained models (ResNet, EfficientNet)
- Open source computer vision community

## 📞 Support

If you encounter any issues or have questions:

1. Check the troubleshooting section above
2. Review error logs
3. Create an issue on the repository
4. Contact the development team

---

**Built with ❤️ for livestock breed identification**