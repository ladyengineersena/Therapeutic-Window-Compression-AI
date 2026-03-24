import torch
import numpy as np
from models.transformer import build_model
from data.simulation import PatientSimulation

def run_demo():
    # Model yükleme
    input_dim = 10
    model = build_model(input_dim=input_dim)
    model.load_state_dict(torch.load("therapeutic_model.pth"))
    model.eval()
    
    sim = PatientSimulation(seq_len=10, feature_dim=input_dim)
    
    print("-" * 50)
    print("Therapeutic Window Compression AI - Hasta Analizi")
    print("-" * 50)
    
    # 2 Örnek: Biri normal, biri daralan aralıklı
    scenarios = [("Normal Seyir", False), ("Riskli Seyir (Aralık Daralıyor)", True)]
    
    for name, is_narrowing in scenarios:
        data, b_true, r_true, i_true = sim.generate_patient(is_narrowing)
        x = torch.FloatTensor(data).unsqueeze(0) # Batch boyutu ekle
        
        with torch.no_grad():
            b_pred, r_pred, logits_pred = model(x)
            i_pred = torch.sigmoid(logits_pred)
            
        print(f"\nSenaryo: {name}")
        print(f"Tahmini Fayda Skoru: {b_pred.item():.4f}")
        print(f"Tahmini Risk Skoru: {r_pred.item():.4f}")
        print(f"Instability (Aralık Kapanma Riski): %{i_pred.item()*100:.2f}")
        
        if i_pred.item() > 0.5:
            print("\n>>> UYARI: BU HASTADA FAYDA–RİSK ARALIĞI KAPANIYOR. <<<")
        else:
            print("\n>>> Durum: Fayda-risk dengesi stabil seyrediyor. <<<")
            
        print("-" * 30)

    print("\n[BİLGİ] AI sadece risk analizi yapar; doz önerisinde bulunmaz.")
    print("-" * 50)

if __name__ == "__main__":
    run_demo()
