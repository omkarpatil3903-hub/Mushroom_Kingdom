# Uncovering The Hidden Treasures of the Mushroom Kingdom: A Classification Analysis

## Prepared For
Smart-Internz  
Artificial Intelligence Guided Project

## By
Omkar Sharad Patil

## On
18 Feb 2026

---

# Mushroom Kingdom Project Report

## 1. Executive Summary
Mushroom Kingdom is an image classification project that identifies three mushroom genera—Boletus, Lactarius, and Russula—using transfer learning and serves predictions through a Flask web application. The system is designed to support safe and fast mushroom recognition from uploaded images.

## 2. Project Proposal

### 2.1 Objective
To develop a deep learning-based image classification system that accurately classifies mushroom images into one of three classes:
- Boletus
- Lactarius
- Russula

### 2.2 Scope
The project includes:
- Dataset organization into training and testing splits
- Image preprocessing and augmentation
- Transfer-learning model training (Xception backbone)
- Model export to `mushroom.h5`
- Flask-based web deployment for inference

The project is limited to three classes and assumes uploaded images are valid mushroom photos with sufficient visual quality.

### 2.3 Problem Statement
Mushroom identification in real-world settings is difficult for non-experts and mistakes can lead to health risks. A lightweight AI-assisted image classifier can improve accessibility and reduce misidentification risks for learners, hobbyists, and food-related users.

### 2.4 Proposed Solution
The solution uses a pre-trained Xception network (`include_top=False`) and a custom softmax head for 3-class classification. Training uses normalized and augmented data, and the final model is integrated with a Flask app for user-friendly prediction with confidence score output.

## 3. Initial Project Planning

### 3.1 Product Backlog (Condensed)
| Sprint | Epic | User Story | Story Points | Priority |
|---|---|---|---:|---|
| Sprint 1 | Model Application | Apply transfer-learning model to uploaded mushroom image | 3 | High |
| Sprint 1 | Application Integration | Integrate trained model with Flask backend | 3 | High |
| Sprint 2 | Image Input | Allow user image upload from browser | 2 | High |
| Sprint 2 | Output Display | Show predicted species and confidence | 2 | High |
| Sprint 3 | Robustness & Security | Add file-type validation, upload size limits, cleanup | 2 | Medium |

### 3.2 Resource Requirements
| Resource Type | Requirement |
|---|---|
| Programming Language | Python |
| DL Framework | TensorFlow / Keras |
| Web Framework | Flask |
| Core Libraries | NumPy, Pillow |
| Development Environment | Jupyter Notebook + VS Code |
| Model Artifact | `Flask/mushroom.h5` |

## 4. Data Collection and Preprocessing

### 4.1 Data Sources and Organization
Dataset is structured by class folders for both training and testing:
- `Dataset/train/{Boletus,Lactarius,Russula}`
- `Dataset/test/{Boletus,Lactarius,Russula}`

### 4.2 Dataset Distribution
| Split | Boletus | Lactarius | Russula | Total |
|---|---:|---:|---:|---:|
| Train | 363 | 307 | 241 | 911 |
| Test | 123 | 103 | 80 | 306 |

Total images used by pipeline: **1217**.

### 4.3 Data Quality Notes
Identified quality considerations:
- Class imbalance (Russula has fewer samples)
- Potential background clutter and lighting variation
- Field-image variability in angle and scale

Mitigations applied:
- Data augmentation (shear, zoom, horizontal flip)
- Uniform input resizing to 224×224
- Pixel normalization (`x / 255.0`)

### 4.4 Preprocessing Pipeline
Implemented preprocessing steps in training and inference include:
1. Image loading and resizing to 224×224
2. RGB tensor conversion
3. Batch dimension expansion
4. Normalization to [0, 1]
5. Augmented training via `ImageDataGenerator`

## 5. Model Development

### 5.1 Model Selection
Selected model: **Xception (transfer learning)**
- Base: `tensorflow.keras.applications.xception.Xception`
- `weights='imagenet'`, `include_top=False`
- Base layers frozen during initial training

### 5.2 Model Head and Compilation
Architecture head:
- `Flatten()`
- `Dense(3, activation='softmax')`

Compile setup:
- Loss: `categorical_crossentropy`
- Optimizer: `adam`
- Metric: `accuracy`

### 5.3 Training Configuration
- Input size: 224×224
- Batch size: 32
- Epochs: 20
- Steps per epoch: `len(training_set)`
- Validation steps: `len(test_set)`

### 5.4 Training and Validation Snapshot
From recorded notebook outputs:
- Best validation accuracy observed: **96.88%** (epochs 13, 14, 16)
- Strong training stability with occasional fluctuation due to augmentation and limited data scale
- Final epoch validation accuracy: **85.94%**

### 5.5 Export and Integration
- Trained model saved to `../Flask/mushroom.h5`
- Flask app loads model at startup and predicts class index using `argmax`
- Class map in production:
  - 0 → Boletus
  - 1 → Lactarius
  - 2 → Russula

## 6. Web Application Results

### 6.1 UI and Workflow
Implemented web workflow:
1. User opens home page
2. Uploads image (`jpg`, `jpeg`, `png`, `webp`)
3. Backend validates file and MIME type
4. Model predicts class and confidence
5. Result is rendered on page

### 6.2 Security and Reliability Features
Current implementation includes:
- Max upload size: 5 MB
- Allowed extensions filtering
- MIME type image check
- Safe filename handling (`secure_filename` + UUID)
- Uploaded file cleanup after prediction

## 7. Advantages and Limitations

### 7.1 Advantages
- Fast image inference through lightweight Flask deployment
- Clear user output with confidence score
- Transfer learning improves performance with moderate dataset size
- Organized dataset and reproducible local training pipeline

### 7.2 Limitations
- Classification is restricted to 3 genera only
- Class imbalance may reduce robustness on underrepresented categories
- Confidence score is not a calibrated uncertainty metric
- Performance may degrade on low-light or heavily occluded images

## 8. Conclusion and Next Steps
The Mushroom Kingdom project successfully demonstrates an end-to-end deep-learning pipeline: curated dataset, transfer-learning training, model export, and web deployment. Based on available notebook logs, the model reaches high peak validation accuracy and provides practical inference through a secure upload pipeline.

### Recommended Next Steps
1. Add more balanced samples for Russula and difficult edge cases
2. Evaluate with confusion matrix and per-class precision/recall
3. Introduce model calibration (temperature scaling) for better confidence interpretation
4. Add top-k prediction display and user guidance text for uncertain cases
5. Deploy with production WSGI server and monitoring for real usage
