# Algorithm that classifies news in one of the 20 groups using BERT

import sklearn
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm

import transformers
from transformers import BertTokenizer

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.datasets import fetch_20newsgroups as news_groups

class BERT(nn.Module):
    def __init__(self):
        super(BERT, self).__init__()
        self.bert = transformers.BertModel.from_pretrained('bert-base-cased')
        self.dropout = nn.Dropout(0.2)
        self.out = nn.Linear(self.bert.config.hidden_size, 20)

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.AdamW(self.parameters(), lr = 1e-5)

    def forward(self, input_ids, attention_mask):
        output = self.bert(input_ids, attention_mask)
        output = output.pooler_output
        output = self.dropout(output)
        output = self.out(output)
        return output
    
    # `train_data` is, in fact, a DataLoader
    def fit(self, train_data):
        num_epochs = 20
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.bert.train()
        for epoch in range(num_epochs):
            i = 0
            for batch in train_data:
                input_ids, attention_mask, labels = batch
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)
                labels = labels.to(device)

                self.optimizer.zero_grad()
                logits = self.forward(input_ids, attention_mask)
                
                logits = logits.view(-1, logits.size(-1))
                labels = labels.view(-1)
                
                loss = self.criterion(logits, labels)
                loss.backward()
                self.optimizer.step()

                print(f"Finished batch {i + 1} of epoch {epoch + 1}.")
                i += 1

            print(f"Epoch {epoch + 1}/{num_epochs}, loss: {loss.item():.4f}") # for debugging purposes only

    
    def eval(self, test_data):
        self.bert.eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        with torch.no_grad():
            correct = 0
            total = 0
            for texts, labels in test_data:
                texts = texts.to(device)
                labels = labels.to(device)
                outputs = self(texts)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
            print(f"Accuracy of BERT on the testing data: {100 * correct / total} %")


def load_data():
    train_data = news_groups(subset = 'train', remove = ("headers", "footers", "quotes"))
    test_data = news_groups(subset = 'test', remove = ("headers", "footers", "quotes"))

    x_train = train_data.data
    y_train = train_data.target
    x_test = test_data.data
    y_test = test_data.target

    return x_train, x_test, y_train, y_test

def preprocess(data, labels, num_workers):
    tokenizer = BertTokenizer.from_pretrained('bert-base-cased')
    inputs = tokenizer.batch_encode_plus(data, add_special_tokens = True, max_length = 512, pad_to_max_length = True, return_tensors = 'pt')
    labels = torch.tensor(labels)
    dataset = TensorDataset(inputs['input_ids'], inputs['attention_mask'], labels)
    dataloader = DataLoader(dataset, batch_size = 512, shuffle = True, num_workers = num_workers)

    return dataloader

def main():
    x_train, x_test, y_train, y_test = load_data()
    train_dataloader = preprocess(x_train, y_train, 16)
    test_dataloader = preprocess(x_test, y_test, 16)
    # model = BERT()
    # model.fit(train_dataloader)
    # model.eval(test_dataloader)

if __name__ == "__main__":
    main()