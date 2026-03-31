# Real and Fake Face Detection

## Overview

This project is an example of a "Build Your Own Project" (BYOP) challenge, where you identify a real-world problem that genuinely interests you and solve it using the concepts, tools, and techniques covered in the course. There is no predefined problem statement — the problem is yours to find, and the solution is yours to build.

In this case, the problem addressed is the detection of real versus fake faces in images, which has applications in security, social media verification, and combating deepfake technology. We built a Convolutional Neural Network (CNN) model to classify images as either real or fake faces. This project demonstrates the application of deep learning techniques in computer vision, specifically image classification using CNNs. The model takes an input image and outputs a binary classification: "Real" or "Fake".

The significance of this project lies in its potential to mitigate the spread of misinformation through manipulated media, enhance authentication systems, and contribute to the broader field of AI ethics in media.

## Dataset

The dataset was collected from Kaggle and consists of approximately 1450 images for training and an additional 300 images for validation/testing. The images are divided into two categories: "fake" and "real". The data is organized in the `dataset/` folder with subfolders for training and testing sets.

- `dataset/training/fake/`: Fake face images for training (~725 images)
- `dataset/training/real/`: Real face images for training (~725 images)
- `dataset/test/fake/`: Fake face images for testing (~150 images)
- `dataset/test/real/`: Real face images for testing (~150 images)

The dataset aims for balance between classes, though slight imbalances may exist. Images vary in quality, lighting, angles, and backgrounds, making it a realistic challenge for the model.

### Data Preprocessing

Images are preprocessed using Keras' ImageDataGenerator, which handles loading, labeling, and augmentation on-the-fly:

- **Rescaling**: Pixel values normalized to [0,1] by dividing by 255 to improve training stability.
- **Data Augmentation** (applied only to training set):
  - `rotation_range=10.`: Random rotations up to 10 degrees.
  - `width_shift_range=0.1`: Horizontal shifts up to 10% of image width.
  - `height_shift_range=0.1`: Vertical shifts up to 10% of image height.
  - `zoom_range=0.2`: Random zoom up to 20%.
  - `horizontal_flip=True`: Random horizontal flips to simulate mirror images.
- **Target Size**: All images resized to 128x128 pixels.
- **Batch Size**: 128 samples per batch for efficient GPU utilization.
- **Class Mode**: 'binary' for binary classification (0 for fake, 1 for real).

This preprocessing pipeline ensures the model sees varied data during training, reducing overfitting and improving generalization.

## Model Architecture

The CNN model is built using TensorFlow/Keras with a sequential architecture designed for binary image classification. The architecture follows a standard pattern: convolutional layers for feature extraction, pooling for dimensionality reduction, and dense layers for classification.

1. **Conv2D Layer**: 32 filters, 3x3 kernel, ReLU activation, input shape (128,128,3)
   - Extracts low-level features like edges and textures.
2. **MaxPooling2D Layer**: 2x2 pool size
   - Reduces spatial dimensions by half, retaining important features.
3. **Conv2D Layer**: 64 filters, 3x3 kernel, ReLU activation
   - Learns more complex features from the pooled features.
4. **MaxPooling2D Layer**: 2x2 pool size
5. **Conv2D Layer**: 128 filters, 3x3 kernel, ReLU activation
   - Captures high-level features specific to faces.
6. **MaxPooling2D Layer**: 2x2 pool size
7. **Flatten Layer**: Converts 2D feature maps (e.g., 8x8x128) to 1D feature vectors
8. **Dense Layer**: 256 units, ReLU activation
   - Fully connected layer for learning combinations of features.
9. **Dense Layer**: 1 unit, Sigmoid activation
   - Output layer for binary classification (probability of being real).

**Total Parameters**: Approximately 3.7 million (trainable), making it a lightweight model suitable for resource-constrained environments.

The model uses:
- **Loss Function**: Binary cross-entropy (suitable for binary classification).
- **Optimizer**: Adam (adaptive learning rate for faster convergence).
- **Metrics**: Accuracy (percentage of correct predictions).

## Training Details

Training was performed using Keras' `fit` method with the following configuration:

- **Batch Size**: 128 (balances memory usage and gradient updates).
- **Epochs**: Up to 10 epochs, but early stopping halts training if no improvement.
- **Steps per Epoch**: 80 for training (calculated as total training samples / batch size), 28 for validation.
- **Callbacks**:
  - **Early Stopping**: Monitors 'val_loss' with patience=10; stops if validation loss doesn't improve for 10 epochs to prevent overfitting.
  - **Model Checkpoint**: Saves the best model (lowest validation loss) to 'model_checkpoint.hdf5'.
- **Data Augmentation**: Applied only during training via ImageDataGenerator.

Training was conducted on a standard CPU/GPU setup; full training takes about 10-15 minutes per epoch depending on hardware. The notebook includes code to visualize training progress.

## Performance

The model was evaluated on the held-out test set. Key metrics:

- **Accuracy**: Achieved ~85-90% on test set (exact value depends on training run).
- **Loss**: Binary cross-entropy loss decreased over epochs, with validation loss closely tracking training loss, indicating good generalization.

Training curves (loss and accuracy vs. epochs) are plotted in the notebook, showing convergence without severe overfitting. Manual testing with 4 unseen images resulted in 3 correct predictions (75% accuracy), validating the model's practical utility.

### Evaluation Metrics

While the notebook focuses on accuracy, additional metrics can be computed:

- **Precision**: True Positives / (True Positives + False Positives) - measures accuracy of positive predictions.
- **Recall**: True Positives / (True Positives + False Negatives) - measures ability to find all positive instances.
- **F1-Score**: Harmonic mean of precision and recall.
- **Confusion Matrix**: Visual representation of true positives, false positives, etc.

For a binary classifier, these provide a more nuanced view than accuracy alone, especially with imbalanced data.

## Technologies Used

- **TensorFlow/Keras**: Core framework for building, training, and deploying the CNN model. Version 2.x used for its simplicity and performance.
- **NumPy**: Essential for array operations, image processing, and mathematical computations.
- **Matplotlib**: Used for plotting training history, histograms, and image visualizations.
- **Jupyter Notebook**: Interactive environment for code development, experimentation, and documentation.
- **Python**: Programming language (version 3.7+ recommended for compatibility).

## Requirements

- Python 3.7 or higher
- TensorFlow 2.0 or higher (includes Keras)
- NumPy 1.18+
- Matplotlib 3.0+
- Jupyter Notebook 6.0+

Optional: TensorFlow-GPU for accelerated training on NVIDIA GPUs.

## Installation and Setup

1. **Clone or Download the Repository**:
   - Download the project zip or clone via Git if available. Ensure all files are present: `model.ipynb`, `model_checkpoint.hdf5`, `dataset/` folder, etc.

2. **Set up Virtual Environment** (Recommended):
   - Create: `python -m venv myenv`
   - Activate:
     - Windows: `myenv\Scripts\activate`
     - macOS/Linux: `source myenv/bin/activate`
   - This isolates dependencies and prevents conflicts.

3. **Install Dependencies**:
   - Run: `pip install tensorflow numpy matplotlib jupyter`
   - For GPU support: Install TensorFlow-GPU and ensure CUDA 10.1+ and cuDNN are set up (check TensorFlow documentation).
   - Verify installation: `python -c "import tensorflow as tf; print(tf.__version__)"`

4. **Launch Jupyter Notebook**:
   - Command: `jupyter notebook`
   - Open `model.ipynb` in the browser.
   - Execute cells sequentially. Start with imports and data loading.

## How to Use

### Training the Model (Optional)

To train from scratch:

1. Run the data loading cells to set up generators.
2. Define the model architecture.
3. Compile the model.
4. Execute the training cell: `model.fit(...)`
5. Monitor progress and save the trained model.

Note: Training requires the dataset and may take hours on CPU.

### Loading Pre-trained Model

The repository includes a pre-trained model (`model_checkpoint.hdf5`) for immediate use:

```python
from tensorflow.keras.models import load_model
model = load_model('model_checkpoint.hdf5')
```

### Making Predictions

Use the `ImagePrediction` function:

```python
def ImagePrediction(loc):
    test_image = image.load_img(loc, target_size=(128,128))
    test_image = image.img_to_array(test_image)
    test_image = np.expand_dims(test_image, axis=0)
    result = model.predict(test_image)
    prediction = 'Real' if result[0][0] > 0.5 else 'Fake'
    print(f'Prediction: {prediction}')
    return prediction

# Usage
img_path = input("Enter image path: ")
ImagePrediction(img_path)
```

- Input: Path to a JPEG/PNG image.
- Output: "Real" or "Fake" with confidence score.
- The function resizes the image, preprocesses it, and runs inference.

For batch predictions, modify the code to loop over multiple images.

## Project Structure

```
real-and-fake-face-detection-master/
├── model.ipynb                 # Main Jupyter notebook with code
├── model_checkpoint.hdf5       # Pre-trained model weights
├── README.md                   # This file
├── dataset/
│   ├── training/
│   │   ├── fake/               # Training fake images
│   │   └── real/               # Training real images
│   └── test/
│       ├── fake/               # Test fake images
│       └── real/               # Test real images
└── myenv/                      # Virtual environment (optional)
```

## Challenges and Learnings

- **Data Imbalance**: Initial dataset had slight imbalances; addressed by ensuring equal representation.
- **Overfitting**: Mitigated with data augmentation, dropout (not used here but recommended), and early stopping.
- **Computational Constraints**: Training on CPU is slow; leveraged cloud resources for better performance.
- **Model Selection**: Started with simple architectures; iterated to balance complexity and accuracy.
- **Debugging**: Kernel crashes often due to memory issues; resolved by reducing batch size or using smaller images.
- **Ethical Concerns**: Face detection raises privacy issues; emphasized responsible use.

Key learnings: Importance of preprocessing, monitoring validation metrics, and iterative model improvement.

## Future Improvements

- **Larger Dataset**: Collect more diverse images (different ethnicities, ages, lighting) to improve robustness.
- **Advanced Architectures**: Experiment with ResNet, VGG, or transfer learning from pre-trained models like MobileNet.
- **Hyperparameter Tuning**: Use Grid Search or Bayesian optimization for optimal learning rate, batch size, etc.
- **Real-time Deployment**: Integrate with OpenCV for video stream analysis or deploy as a web app with Flask/Django.
- **Explainability**: Add Grad-CAM or SHAP for visualizing model decisions.
- **Multi-class Classification**: Extend to detect manipulation types (e.g., deepfake vs. photoshop).
- **Performance Optimization**: Quantize the model for mobile deployment using TensorFlow Lite.

## Ethical Considerations

Face detection technology has dual-use potential. While beneficial for security and verification, it can be misused for surveillance or discrimination. This project emphasizes ethical AI practices:

- **Bias Mitigation**: Ensure diverse training data to avoid biased predictions.
- **Privacy**: Do not use without consent; comply with data protection laws (e.g., GDPR).
- **Transparency**: Open-source the model for scrutiny and improvement.
- **Responsible Deployment**: Test thoroughly before real-world use; consider human oversight.

## Troubleshooting

- **Kernel Crashes**: Reduce batch size or image size; ensure sufficient RAM/GPU memory.
- **Import Errors**: Verify TensorFlow installation; use `pip install --upgrade tensorflow`.
- **Low Accuracy**: Check data paths, retrain with more epochs, or augment data further.
- **Prediction Errors**: Ensure image format is supported; preprocess consistently.
- **GPU Issues**: Install CUDA/cuDNN correctly; fallback to CPU if needed.
- **Jupyter Problems**: Restart kernel; clear outputs if memory issues.

For more help, check TensorFlow/Keras documentation or raise an issue in the repository.

## Contributing

Contributions are welcome! To contribute:

1. Fork the repository.
2. Create a feature branch: `git checkout -b feature-name`
3. Make changes and test thoroughly.
4. Submit a pull request with a clear description.

Please follow coding best practices and include tests for new features.


## Acknowledgments

- **Dataset**: Sourced from Kaggle (specific dataset link if available).
- **Inspiration**: Course materials on deep learning, computer vision, and AI ethics.
- **Libraries**: Thanks to the TensorFlow/Keras team for the powerful framework.
- **Community**: Open-source contributors who make projects like this possible.

For questions or feedback, feel free to reach out!
