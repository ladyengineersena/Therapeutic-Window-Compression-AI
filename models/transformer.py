import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class BenefitRiskEmbedding(nn.Module):
    """
    Hastanın klinik verilerini Fayda (Benefit) ve Risk boyutlarına gömen katman.
    """
    def __init__(self, input_dim, embed_dim):
        super(BenefitRiskEmbedding, self).__init__()
        self.benefit_fc = nn.Linear(input_dim, embed_dim)
        self.risk_fc = nn.Linear(input_dim, embed_dim)
        
    def forward(self, x):
        # x: [batch_size, seq_len, input_dim]
        benefit_emb = torch.tanh(self.benefit_fc(x))
        risk_emb = torch.tanh(self.risk_fc(x))
        # [batch_size, seq_len, 2 * embed_dim]
        return torch.cat([benefit_emb, risk_emb], dim=-1)

class DualHeadTransformer(nn.Module):
    """
    Dual-head Transformer yapısı: 
    Aynı encoder üzerinden hem fayda hem de risk trendlerini öğrenir.
    """
    def __init__(self, input_dim, model_dim, nhead, num_layers, dropout=0.1):
        super(DualHeadTransformer, self).__init__()
        
        self.embedding = BenefitRiskEmbedding(input_dim, model_dim // 2)
        self.pos_encoder = PositionalEncoding(model_dim)
        
        encoder_layers = nn.TransformerEncoderLayer(d_model=model_dim, nhead=nhead, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
        
        # Dual-head çıkışları
        self.benefit_head = nn.Linear(model_dim, 1)
        self.risk_head = nn.Linear(model_dim, 1)
        
        # Time-to-instability head (zaman serisi tahmini için)
        self.instability_head = nn.Linear(model_dim, 1)

    def forward(self, x):
        # x shape: [batch_size, seq_len, input_dim]
        embedded = self.embedding(x)
        embedded = self.pos_encoder(embedded)
        
        # Transformer encoder
        features = self.transformer_encoder(embedded)
        
        # Son zaman adımındaki özellikleri al
        last_features = features[:, -1, :]
        
        benefit_score = self.benefit_head(last_features)
        risk_score = self.risk_head(last_features)
        instability_logits = self.instability_head(last_features)
        
        return benefit_score, risk_score, instability_logits

def build_model(input_dim=10, model_dim=64, nhead=4, num_layers=2):
    return DualHeadTransformer(input_dim, model_dim, nhead, num_layers)
