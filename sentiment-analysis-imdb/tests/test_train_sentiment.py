import torch
from train_sentiment import SimpleLSTM
def test_lstm_forward():
    m = SimpleLSTM(vocab_size=100, embed_dim=8, hidden=8)
    x = torch.randint(0, 100, (2,10))
    y = m(x)
    assert y.shape == (2,1)
