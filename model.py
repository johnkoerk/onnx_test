from generate_data import WaveDataset
import torch
import torch.nn as nn

class NeuralNetwork(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(NeuralNetwork, self).__init__()
        self.layer1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out = self.layer1(x)
        out = self.relu(out)
        out = self.layer2(out)
        return out
    
def train(num_epochs, train_loader, model, criterion, optimizer, device, n_total_steps):
    model.train()
    for epoch in range(num_epochs):
        for i, (waves, labels) in enumerate(train_loader):
            waves = waves.to(device)
            labels = labels.to(device)

            # forward pass
            outputs = model(waves)
            loss = criterion(outputs, labels)

            # back propogation
            loss.backward()

            # update weights/reset
            optimizer.step()
            optimizer.zero_grad()

            if (i+1) % 25 == 0:
                print(f'Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{n_total_steps}], Loss: {loss.item():.4f}')

def test(test_loader, model, device):
    model.eval()
    with torch.no_grad():
        n_correct = 0
        n_samples = len(test_loader.dataset)

        for waves, labels in test_loader:
            waves = waves.to(device)
            labels = labels.to(device)

            outputs = model(waves)

            _, predicted = torch.max(outputs, 1)
            n_correct += (predicted == labels).sum().item()

        acc = n_correct / n_samples
        print(f'Accuracy of the network on the {n_samples} test waves: {100*acc} %')

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    input_size = 100
    hidden_size = 128
    num_classes = 3
    num_epochs = 50
    batch_size = 320
    learning_rate = 0.001

    train_dataset = WaveDataset(num_samples=24000)
    test_dataset = WaveDataset(num_samples=6000)

    train_loader = torch.utils.data.DataLoader(dataset=train_dataset,
                                               batch_size=batch_size,
                                               shuffle=True)

    test_loader = torch.utils.data.DataLoader(dataset=test_dataset,
                                              batch_size=batch_size,
                                              shuffle=False)

    model = NeuralNetwork(input_size, hidden_size, num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    n_total_steps = len(train_loader)

    train(num_epochs, train_loader, model, criterion, optimizer, device, n_total_steps)

    test(test_loader, model, device)

    torch.save(model.state_dict(), "pytorch_model.pt")

if __name__ == "__main__":
    main()