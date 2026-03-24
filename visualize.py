import torch
import numpy as np
import matplotlib.pyplot as plt
from models.transformer import build_model
from data.simulation import PatientSimulation
import os

def visualize_window_compression():
    # Model yükleme
    input_dim = 10
    model = build_model(input_dim=input_dim)
    if not os.path.exists("therapeutic_model.pth"):
        print("Hata: 'therapeutic_model.pth' bulunamadı. Lütfen önce train.py scriptini çalıştırın.")
        return
        
    model.load_state_dict(torch.load("therapeutic_model.pth"))
    model.eval()
    
    sim = PatientSimulation(seq_len=20, feature_dim=input_dim) # Daha uzun sekans
    
    # Riskli senaryo üret
    data, b_true, r_true, i_true = sim.generate_patient(is_narrowing=True)
    
    # Zaman adımları boyunca tahmini izle
    benefits = []
    risks = []
    instabilities = []
    
    print("Zaman serisi analizi yapılıyor...")
    
    for t in range(5, len(data) + 1):
        sub_data = data[:t, :]
        x = torch.FloatTensor(sub_data).unsqueeze(0)
        
        with torch.no_grad():
            b_pred, r_pred, logits_pred = model(x)
            i_pred = torch.sigmoid(logits_pred)
            
        benefits.append(b_pred.item())
        risks.append(r_pred.item())
        instabilities.append(i_pred.item())

    # Görselleştirme
    plt.figure(figsize=(12, 6))
    
    # Üst grafik: Fayda vs Risk
    plt.subplot(2, 1, 1)
    time_steps = range(5, len(data) + 1)
    plt.plot(time_steps, benefits, 'g-o', label='Tahmini Fayda (Benefit)')
    plt.plot(time_steps, risks, 'r-s', label='Tahmini Risk (Risk)')
    plt.fill_between(time_steps, benefits, risks, where=(np.array(benefits) > np.array(risks)), 
                     color='green', alpha=0.2, label='Güvenli Aralık')
    plt.fill_between(time_steps, benefits, risks, where=(np.array(benefits) <= np.array(risks)), 
                     color='red', alpha=0.3, label='Kritik Bölge')
    plt.title("Tedavi Aralığı Sıkışması (Therapeutic Window Compression) Analizi")
    plt.ylabel("Skor")
    plt.legend()
    plt.grid(True)

    # Alt grafik: Instability Riski
    plt.subplot(2, 1, 2)
    plt.plot(time_steps, instabilities, 'm-x', label='Instability Riski')
    plt.axhline(y=0.5, color='gray', linestyle='--', label='Eşik Değer (0.5)')
    plt.xlabel("Zaman Adımı")
    plt.ylabel("Olasılık")
    plt.title("Aralık Kapanma Olasılığı")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("window_analysis.png")
    print("Analiz grafiği 'window_analysis.png' olarak kaydedildi.")
    plt.show()

if __name__ == "__main__":
    visualize_window_compression()
