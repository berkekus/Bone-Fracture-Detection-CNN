"""
Bone Fracture Classification System using Transfer Learning
SENG445 Term Project - Automatic Bone Fracture Detection from X-Ray Images
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score
import numpy as np
from PIL import Image
import os
try:
    from tqdm import tqdm
except ImportError:
    class tqdm:
        def __init__(self, iterable, desc='', **kwargs):
            self.iterable = iterable
            self.desc = desc
        def __iter__(self):
            return iter(self.iterable)
        def set_postfix(self, **kwargs):
            pass
import warnings
warnings.filterwarnings('ignore')

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Configuration
DATA_ROOT = 'data'
FRACTURE_DIR = os.path.join(DATA_ROOT, 'fracture')
NORMAL_DIR = os.path.join(DATA_ROOT, 'normal')
BATCH_SIZE = 16
NUM_EPOCHS = 30
LEARNING_RATE = 0.001
NUM_FOLDS = 10
NUM_CLASSES = 2

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
    torch.cuda.manual_seed_all(42)


class BoneFractureDataset(Dataset):
    """Custom dataset class for bone fracture X-ray images"""
    
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load image
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a blank image if loading fails
            image = Image.new('RGB', (224, 224), color='black')
        
        # Apply transformations
        if self.transform:
            image = self.transform(image)
        
        return image, label


def load_image_paths():
    """Load all image paths and labels"""
    image_paths = []
    labels = []
    
    # Load fracture images (label = 1)
    if os.path.exists(FRACTURE_DIR):
        fracture_files = [f for f in os.listdir(FRACTURE_DIR) 
                         if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        for filename in fracture_files:
            image_paths.append(os.path.join(FRACTURE_DIR, filename))
            labels.append(1)
        print(f"Loaded {len(fracture_files)} fracture images")
    else:
        print(f"Warning: {FRACTURE_DIR} not found")
    
    # Load normal images (label = 0)
    if os.path.exists(NORMAL_DIR):
        normal_files = [f for f in os.listdir(NORMAL_DIR) 
                       if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        for filename in normal_files:
            image_paths.append(os.path.join(NORMAL_DIR, filename))
            labels.append(0)
        print(f"Loaded {len(normal_files)} normal images")
    else:
        print(f"Warning: {NORMAL_DIR} not found")
    
    return np.array(image_paths), np.array(labels)


def get_train_transforms():
    """Strong data augmentation for training set"""
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomRotation(degrees=15),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def get_val_transforms():
    """Minimal transformation for validation set (no augmentation)"""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def create_model():
    """Create a ResNet50 model with transfer learning"""
    # Load pretrained ResNet50
    model = models.resnet50(pretrained=True)
    
    # Freeze early layers for transfer learning
    for param in model.parameters():
        param.requires_grad = False
    
    # Replace the final fully connected layer
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_features, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, NUM_CLASSES)
    )
    
    # Unfreeze the last few layers for fine-tuning
    for param in model.layer4.parameters():
        param.requires_grad = True
    for param in model.fc.parameters():
        param.requires_grad = True
    
    return model.to(device)


def train_epoch(model, train_loader, criterion, optimizer, epoch):
    """Train the model for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{NUM_EPOCHS}')
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100*correct/total:.2f}%'})
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    return epoch_loss, epoch_acc


def validate(model, val_loader, criterion):
    """Validate the model"""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    val_loss = running_loss / len(val_loader)
    val_acc = accuracy_score(all_labels, all_preds) * 100
    
    return val_loss, val_acc, all_preds, all_labels


def train_fold(model, train_loader, val_loader, fold_num):
    """Train model for a single fold"""
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    best_val_acc = 0.0
    patience_counter = 0
    max_patience = 10
    
    for epoch in range(NUM_EPOCHS):
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, epoch)
        
        # Validate
        val_loss, val_acc, _, _ = validate(model, val_loader, criterion)
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Early stopping
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= max_patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
        
        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1}: Train Loss={train_loss:.4f}, Train Acc={train_acc:.2f}%, "
                  f"Val Loss={val_loss:.4f}, Val Acc={val_acc:.2f}%")
    
    return best_val_acc


def main():
    """Main function implementing 10-fold cross-validation"""
    print("=" * 60)
    print("Bone Fracture Classification System")
    print("Using Transfer Learning with ResNet50")
    print("=" * 60)
    
    # Load all image paths and labels
    image_paths, labels = load_image_paths()
    
    if len(image_paths) == 0:
        print("Error: No images found. Please check the data directory structure.")
        return
    
    print(f"\nTotal images loaded: {len(image_paths)}")
    print(f"Fracture images: {np.sum(labels == 1)}")
    print(f"Normal images: {np.sum(labels == 0)}")
    print(f"\nStarting {NUM_FOLDS}-Fold Cross-Validation...\n")
    
    # Initialize KFold
    kfold = KFold(n_splits=NUM_FOLDS, shuffle=True, random_state=42)
    
    fold_accuracies = []
    
    # 10-Fold Cross-Validation Loop
    for fold, (train_idx, val_idx) in enumerate(kfold.split(image_paths)):
        print(f"\n{'='*60}")
        print(f"Fold {fold + 1}/{NUM_FOLDS}")
        print(f"{'='*60}")
        
        # Split data for this fold
        train_paths = image_paths[train_idx]
        train_labels = labels[train_idx]
        val_paths = image_paths[val_idx]
        val_labels = labels[val_idx]
        
        print(f"Train samples: {len(train_paths)} (Fracture: {np.sum(train_labels==1)}, "
              f"Normal: {np.sum(train_labels==0)})")
        print(f"Val samples: {len(val_paths)} (Fracture: {np.sum(val_labels==1)}, "
              f"Normal: {np.sum(val_labels==0)})")
        
        # Create transforms for this fold (prevent data leakage)
        train_transform = get_train_transforms()
        val_transform = get_val_transforms()
        
        # Create datasets for this fold
        train_dataset = BoneFractureDataset(train_paths, train_labels, transform=train_transform)
        val_dataset = BoneFractureDataset(val_paths, val_labels, transform=val_transform)
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True
        )
        val_loader = DataLoader(
            val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True
        )
        
        # Create a NEW model instance for this fold (prevent data leakage)
        model = create_model()
        
        # Train the model for this fold
        fold_acc = train_fold(model, train_loader, val_loader, fold)
        
        # Final validation
        _, final_acc, _, _ = validate(model, val_loader, nn.CrossEntropyLoss())
        
        fold_accuracies.append(final_acc)
        print(f"\nFold {fold + 1} Accuracy: {final_acc:.2f}%")
        
        # Clean up
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    # Print final results
    print("\n" + "=" * 60)
    print("CROSS-VALIDATION RESULTS")
    print("=" * 60)
    for fold, acc in enumerate(fold_accuracies, 1):
        print(f"Fold {fold}: {acc:.2f}%")
    
    mean_accuracy = np.mean(fold_accuracies)
    std_accuracy = np.std(fold_accuracies)
    
    print(f"\nMean Accuracy: {mean_accuracy:.2f}%")
    print(f"Standard Deviation: {std_accuracy:.2f}%")
    print(f"Min Accuracy: {np.min(fold_accuracies):.2f}%")
    print(f"Max Accuracy: {np.max(fold_accuracies):.2f}%")
    print("=" * 60)
    
    if mean_accuracy >= 95.0:
        print("\n✓ Target accuracy of 95% achieved!")
    else:
        print(f"\n⚠ Target accuracy of 95% not reached. Current: {mean_accuracy:.2f}%")


if __name__ == "__main__":
    main()

