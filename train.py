import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from models.transformer import build_model
from data.simulation import get_dataloader
from tqdm import tqdm

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def train():
    set_seed(42)
    
    # Hiperparametreler
    epochs = 15
    batch_size = 32
    input_dim = 10
    model_dim = 64
    nhead = 4
    num_layers = 2
    
    # Model ve Veri
    model = build_model(input_dim, model_dim, nhead, num_layers)
    train_loader = get_dataloader(batch_size=batch_size, num_samples=1600)
    val_loader = get_dataloader(batch_size=batch_size, num_samples=400)
    
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    bce_with_logits_criterion = nn.BCEWithLogitsLoss()

    best_val_loss = float('inf')

    for epoch in range(epochs):
        model.train()
        total_train_loss = 0
        for batch_idx, (data, labels) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")):
            optimizer.zero_grad()
            
            target_benefit = labels[:, 0:1]
            target_risk = labels[:, 1:2]
            target_instability = labels[:, 2:3]
            
            pred_benefit, pred_risk, pred_logits = model(data)
            
            loss_benefit = criterion(pred_benefit, target_benefit)
            loss_risk = criterion(pred_risk, target_risk)
            loss_instability = bce_with_logits_criterion(pred_logits, target_instability)
            
            loss = loss_benefit + loss_risk + loss_instability
            loss.backward()
            optimizer.step()
            
            total_train_loss += loss.item()
            
        # Validation
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for data, labels in val_loader:
                target_benefit = labels[:, 0:1]
                target_risk = labels[:, 1:2]
                target_instability = labels[:, 2:3]
                
                pred_benefit, pred_risk, pred_logits = model(data)
                
                v_loss_b = criterion(pred_benefit, target_benefit)
                v_loss_r = criterion(pred_risk, target_risk)
                v_loss_i = bce_with_logits_criterion(pred_logits, target_instability)
                
                total_val_loss += (v_loss_b + v_loss_r + v_loss_i).item()
        
        avg_train_loss = total_train_loss / len(train_loader)
        avg_val_loss = total_val_loss / len(val_loader)
        
        print(f"Epoch {epoch+1}: Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "therapeutic_model.pth")
            print(f"Model checkpoint kaydedildi (Val Loss: {best_val_loss:.4f})")

    print("Eğitim tamamlandı.")

if __name__ == "__main__":
    train()
