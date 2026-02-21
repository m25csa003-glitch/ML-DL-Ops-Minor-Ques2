import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights
from datasets import load_dataset
import wandb
from huggingface_hub import HfApi, hf_hub_download, login
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score
import os

# ================= Configuration =================
# Replace these with your actual details!
HF_TOKEN = "Hidden"
WANDB_TOKEN = "Hidden"
REPO_ID = "Despo08/stl10-resnet18" # e.g., "akshatjain/stl10-resnet18"

EPOCHS = 5 # 5 epochs should easily cross the 75% threshold
BATCH_SIZE = 32

# Login to services
login(token=HF_TOKEN)
wandb.login(key=WANDB_TOKEN)
wandb.init(project="stl10-classification", name="resnet18-docker-run")

# Hardware setup (Will use 'mps' if run locally on Mac M-series, or CPU inside standard Docker)
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"Training on device: {device}")

class_names = ["airplane", "bird", "car", "cat", "deer", "dog", "horse", "monkey", "ship", "truck"]

# ================= Q1 & Q2: Load Data & Custom Dataloader =================
print("Step 1 & 2: Loading dataset and applying transformations...")
dataset = load_dataset("Chiranjeev007/STL-10_Subset")

# ResNet requires 224x224 and specific normalization
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, hf_data, transform):
        self.data = hf_data
        self.transform = transform
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        img = self.data[idx]['image'].convert('RGB')
        return self.transform(img), self.data[idx]['label']

train_loader = torch.utils.data.DataLoader(CustomDataset(dataset['train'], transform), batch_size=BATCH_SIZE, shuffle=True)
val_loader = torch.utils.data.DataLoader(CustomDataset(dataset['validation'], transform), batch_size=BATCH_SIZE, shuffle=False)
test_loader = torch.utils.data.DataLoader(CustomDataset(dataset['test'], transform), batch_size=BATCH_SIZE, shuffle=False)

# ================= Q3: Pretrained ResNet-18 =================
print("Step 3: Initializing Pretrained ResNet-18...")
model = resnet18(weights=ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 10) # 10 classes for STL-10
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# ================= Q4: Train and Plot Loss/Accuracy on WandB =================
print("Step 4: Training and logging to WandB...")
best_val_acc = 0.0

for epoch in range(EPOCHS):
    model.train()
    train_loss, train_correct, train_total = 0, 0, 0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        _, predicted = outputs.max(1)
        train_total += labels.size(0)
        train_correct += predicted.eq(labels).sum().item()
        
    # Validation loop
    model.eval()
    val_loss, val_correct, val_total = 0, 0, 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            _, predicted = outputs.max(1)
            val_total += labels.size(0)
            val_correct += predicted.eq(labels).sum().item()

    t_acc = train_correct / train_total
    v_acc = val_correct / val_total
    
    # Logging Step 4
    wandb.log({"Train Loss": train_loss/len(train_loader), "Train Acc": t_acc, 
               "Val Loss": val_loss/len(val_loader), "Val Acc": v_acc, "Epoch": epoch+1})
    
    if v_acc > best_val_acc:
        best_val_acc = v_acc
        torch.save(model.state_dict(), "best_model.pth")
        print(f"Epoch {epoch+1}: New best model saved (Val Acc: {v_acc:.4f})")

# ================= Q5: Push best model to HuggingFace =================
print("Step 5: Pushing best model to HuggingFace...")
api = HfApi()
api.create_repo(repo_id=REPO_ID, exist_ok=True)
api.upload_file(
    path_or_fileobj="best_model.pth",
    path_in_repo="best_model.pth",
    repo_id=REPO_ID
)

# ================= Q6: Load the model from HuggingFace =================
print("Step 6: Loading model from HuggingFace for evaluation...")
downloaded_model_path = hf_hub_download(repo_id=REPO_ID, filename="best_model.pth")
eval_model = resnet18()
eval_model.fc = nn.Linear(eval_model.fc.in_features, 10)
eval_model.load_state_dict(torch.load(downloaded_model_path, map_location=device))
eval_model = eval_model.to(device)
eval_model.eval()

# ================= Evaluation (Q7, Q8, Q9, Q10) =================
print("Running final evaluation on Test Set...")
all_preds, all_labels = [], []
correct_samples, incorrect_samples = [], []

with torch.no_grad():
    for i in range(len(dataset['test'])):
        raw_img = dataset['test'][i]['image'].convert('RGB')
        label = dataset['test'][i]['label']
        input_tensor = transform(raw_img).unsqueeze(0).to(device)
        
        output = eval_model(input_tensor)
        pred = output.argmax(dim=1).item()
        
        all_preds.append(pred)
        all_labels.append(label)
        
        # Collect for Step 9
        if pred == label and len(correct_samples) < 10:
            correct_samples.append([wandb.Image(raw_img), class_names[pred], class_names[label]])
        elif pred != label and len(incorrect_samples) < 10:
            incorrect_samples.append([wandb.Image(raw_img), class_names[pred], class_names[label]])

# Calculate Step 10 Metrics
test_acc = accuracy_score(all_labels, all_preds)
class_correct = list(0. for i in range(10))
class_total = list(0. for i in range(10))
for p, l in zip(all_preds, all_labels):
    if p == l: class_correct[l] += 1
    class_total[l] += 1

print("\n" + "="*40)
print(f"Q10(a) FINAL TEST ACCURACY: {test_acc * 100:.2f}%")
print("="*40)
print("Q10(b) CLASS-WISE ACCURACY:")
class_accuracies = {}
for i in range(10):
    acc = 100 * class_correct[i] / class_total[i] if class_total[i] > 0 else 0
    class_accuracies[class_names[i]] = acc
    print(f"Class {i} ({class_names[i]}): {acc:.2f}%")
print("="*40 + "\n")

# Q7: Confusion Matrix
wandb.log({"Q7_Confusion_Matrix": wandb.plot.confusion_matrix(
    preds=all_preds, y_true=all_labels, class_names=class_names)})

# Q8: Bar Plot of Class-wise accuracy
fig, ax = plt.subplots()
ax.bar(class_accuracies.keys(), class_accuracies.values(), color='skyblue')
plt.xticks(rotation=45)
plt.ylabel('Accuracy (%)')
plt.title('Class-wise Accuracy')
plt.tight_layout()
wandb.log({"Q8_Class_wise_Accuracy_Plot": wandb.Image(plt)})

# Q9: Show 20 test samples
sample_table = wandb.Table(columns=["Image", "Predicted Label", "Actual Label"])
for row in correct_samples + incorrect_samples:
    sample_table.add_data(*row)
wandb.log({"Q9_Test_Samples": sample_table})

wandb.finish()
print("Process Complete! Everything is logged to WandB.")