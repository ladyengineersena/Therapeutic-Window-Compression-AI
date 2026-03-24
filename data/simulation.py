import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

class PatientSimulation:
    """
    Tedavi aralığının (Therapeutic Window) zamanla daraldığı 
    vaka senaryolarını simüle eden veri üretici.
    """
    def __init__(self, seq_len=10, feature_dim=10):
        self.seq_len = seq_len
        self.feature_dim = feature_dim

    def generate_patient(self, is_narrowing=False):
        """
        Bir hasta için zaman serisi verisi üretir.
        is_narrowing: True ise fayda-risk aralığının kapandığı senaryo.
        """
        data = np.random.randn(self.seq_len, self.feature_dim)
        
        # Zaman etkisi ekleyelim (lineer trend)
        time_steps = np.arange(self.seq_len).reshape(-1, 1)
        
        if is_narrowing:
            # Fayda düşerken riskin artması senaryosu
            benefit_trend = 1.0 - (time_steps * 0.05) + np.random.normal(0, 0.05, (self.seq_len, 1))
            risk_trend = 0.2 + (time_steps * 0.07) + np.random.normal(0, 0.05, (self.seq_len, 1))
        else:
            # Stabil seyir senaryosu
            benefit_trend = 0.8 + np.random.normal(0, 0.05, (self.seq_len, 1))
            risk_trend = 0.2 + np.random.normal(0, 0.05, (self.seq_len, 1))
            
        # Bu trendleri veri setine gizli özellikler olarak ekleyelim (modelin öğrenmesi için)
        data[:, 0:1] = benefit_trend
        data[:, 1:2] = risk_trend
        
        benefit_label = benefit_trend[-1, 0]
        risk_label = risk_trend[-1, 0]
        
        # Instability (Aralığın kapanma riski)
        # Eğer benefit < risk + threshold ise instability yüksek olur
        threshold = 0.2
        instability_label = 1.0 if (benefit_label - risk_label) < threshold else 0.0
        
        return data, benefit_label, risk_label, instability_label

class TherapeuticDataset(Dataset):
    def __init__(self, num_samples=1000, seq_len=10, feature_dim=10):
        self.data = []
        self.labels = []
        sim = PatientSimulation(seq_len, feature_dim)
        
        for _ in range(num_samples):
            is_narrowing = np.random.choice([True, False])
            x, b, r, i = sim.generate_patient(is_narrowing)
            self.data.append(x)
            self.labels.append([b, r, i])
            
        self.data = torch.FloatTensor(np.array(self.data))
        self.labels = torch.FloatTensor(np.array(self.labels))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

def get_dataloader(batch_size=32, num_samples=1000):
    dataset = TherapeuticDataset(num_samples=num_samples)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)
