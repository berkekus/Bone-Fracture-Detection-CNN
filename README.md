# Bone Fracture Classification using Transfer Learning (ResNet50)

This project is an advanced **Deep Learning** application developed for the **SENG445** course, aiming to automatically classify X-ray images as "Fracture" or "Normal".

By employing **Transfer Learning (ResNet50)** and robust **Data Augmentation** techniques, this project achieved a mean accuracy of **95.26%**, significantly outperforming the baseline accuracy of 88% established in the reference study.

---

## 🚀 Key Features

- **🧠 Model Architecture:** ResNet50 (Pre-trained on ImageNet).
- **🛠️ Method:** Transfer Learning with Fine-Tuning (not just feature extraction).
- **📊 Validation:** 10-Fold Cross-Validation for reliable performance estimation.
- **🔄 Data Augmentation:** Random rotation, flipping, affine transformations, and color jittering to prevent overfitting.
- **🛡️ Data Leakage Prevention:** Strict isolation of training and validation sets within each fold.
- **📈 High Accuracy:** **95.26%** Mean Accuracy (Surpassing the 88% baseline).
- **⚡ Performance:** Optimized for CUDA execution; runs in ~3-4 minutes on Google Colab T4 GPU.

---

## 🔬 Methodology

Unlike traditional feature extraction methods, this project **fine-tunes** the model specifically for the medical imaging domain.

1.  **Preprocessing:** Images are resized to `224x224` and normalized using ImageNet mean and standard deviation.
2.  **Augmentation:** To improve generalization on the small dataset, strong augmentation is applied to the training set:
    - `RandomRotation` (15 degrees)
    - `RandomHorizontalFlip` & `RandomVerticalFlip`
    - `RandomAffine` & `ColorJitter`
3.  **Training Strategy:** The ResNet50 backbone is frozen initially, and a custom fully connected head is trained. Layers are dynamically optimized using `Adam`.
4.  **Smart Training:** Implements **Early Stopping** and **Learning Rate Scheduling** (`ReduceLROnPlateau`) to ensure the model converges to the best possible state without overfitting.

---

## 📚 Dataset & Academic Reference

This project utilizes the specific dataset referenced in the course material and the associated academic article.

**Reference Article:**
> Şahin, M. E. (2023). *Image processing and machine learning-based bone fracture detection and classification using X-ray images*. DOI: 10.1002/ima.22849

**Dataset Source:**
The dataset is hosted on Mendeley Data as specified in the article's "Data Availability Statement".
* **Link:** [Mendeley Data - Wrist Fracture X-rays](https://data.mendeley.com/datasets/xbdsnzr8ct/1)

---
## 📂 Project Structure

For the script to run correctly, the dataset must be organized as follows:

```text
Project_Root/
│
├── main.py            # The main training script
├── requirements.txt   # List of dependencies
├── data/
│    ├── fracture/     # Fracture images (Label: 1)
│    │    ├── img1.jpg
│    │    └── ...
│    └── normal/       # Normal images (Label: 0)
│         ├── imgA.jpg
│         └── ...

```
## 🛠️ Installation & Usage
This project is built using PyTorch. Follow these steps to run it locally or on Colab.

**1. Install Dependencies**

pip install torch torchvision numpy scikit-learn pillow tqdm

**2. Prepare the Data**

Download the dataset from the link provided above. Extract the contents into a folder named data in the project root directory.

**3. Run the Training**

python main.py

---
## 📊 Results (10-Fold Cross-Validation)
The model was evaluated using 10-Fold Cross-Validation to ensure statistical robustness.
| Metric | Value |
| :--- | :--- |
| **Mean Accuracy** | **95.26%** |
| **Min Accuracy** | 84.21% |
| **Max Accuracy** | 100.00% |
| **Standard Deviation** | 5.98% |

*The achieved accuracy of 95.26% demonstrates the effectiveness of Deep Learning and Augmentation compared to traditional Machine Learning methods.*

---
## 👤 Author

**İzzettin Berke Kuş**
- 💻 [GitHub Profile](https://github.com/berkekus)
- 📧 [Email](izzettinberke@gmail.com)

---
*Developed by **İzzettin Berke Kuş** using PyTorch.*

