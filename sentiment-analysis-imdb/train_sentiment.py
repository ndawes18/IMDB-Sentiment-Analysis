# train_sentiment.py
import argparse, torch, os
from torch import nn
class SimpleLSTM(nn.Module):
    def __init__(self, vocab_size=20000, embed_dim=64, hidden=64):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)
    def forward(self, x):
        x = self.embed(x)
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return torch.sigmoid(self.fc(out))
def main(epochs=1):
    model = SimpleLSTM()
    os.makedirs('models', exist_ok=True)
    torch.save(model.state_dict(), 'models/sentiment_lstm.pt')
    print('Saved model to models/sentiment_lstm.pt')
if __name__=='__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--epochs', type=int, default=1)
    args = parser.parse_args(); main(epochs=args.epochs)
