import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import random
import matplotlib.pyplot as plt
import base64
from io import BytesIO




class GeneralGenerativeAI(nn.Module):
    def __init__(self, vocab_size, d_model=256):
        super().__init__()

        self.text_encoder = nn.Embedding(vocab_size, d_model)
        self.image_encoder = nn.Linear(64*64*3, d_model)
        self.audio_encoder = nn.Linear(16000, d_model)
        self.scene_encoder = nn.Linear(128*128*3, d_model)

        self.transformer_blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model, nhead=8, dim_feedforward=512) for _ in range(6) 
        ])

        self.text_head = nn.Linear(d_model, vocab_size)
        self.image_head = nn.Linear(d_model, 64*64*3)
        self.audio_head = nn.Linear(d_model, 16000) 
        self.scene_head = nn.Linear(d_model, 128*128*3) 

    def forward(self, x, input_type='text', output_type='text'):
        if input_type == 'text':
            x = self.text_encoder(x)  # [batch, seq_len, d_model]
            x = x.transpose(0, 1)     # [seq_len, batch, d_model]
        elif input_type == 'image':
            x = self.image_encoder(x.view(x.size(0), -1)).unsqueeze(0)  # [1, batch, d_model]
        elif input_type == 'audio':
            x = self.audio_encoder(x).unsqueeze(0)  # [1, batch, d_model]
        elif input_type == 'scene':
            x = self.scene_encoder(x.view(x.size(0), -1)).unsqueeze(0)  # [1, batch, d_model]
        else:
            raise ValueError("Unsupported input type")

        for block in self.transformer_blocks:
            x = block(x)

        if input_type == 'text':
            x = x.transpose(0, 1)  # [batch, seq_len, d_model]
        else:
            x = x.squeeze(0)       # [batch, d_model]

        if output_type == 'text':
            return self.text_head(x)
        elif output_type == 'image':
            if input_type == 'text':
               x_pooled = x.mean(dim=1)
            else:
               x_pooled = x  # Already [batch, d_model]
            return self.image_head(x_pooled).reshape(-1, 64, 64, 3)
        elif output_type == 'audio':
            return self.audio_head(x)
        elif output_type == 'scene':
            if input_type == 'text':
               x_pooled = x.mean(dim=1)
            else:
               x_pooled = x
            return self.scene_head(x_pooled).reshape(-1, 128, 128, 3)





class ToyMultiModalDataset(Dataset):
    def __init__(self, vocab_size=1000, num_samples= 1000):
        self.data = []
        for _ in range(num_samples):
            text = torch.randint(0, vocab_size, (10,))
            audio = torch.randn(16000)
            image = torch.randn(64, 64, 3)
            scene = torch.randn(128, 128, 3)
            self.data.append((text, audio, image, scene))

    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        return self.data[idx]
vocab_size = 1000
dataset = ToyMultiModalDataset(vocab_size=vocab_size)
loader = DataLoader(dataset, batch_size=8, shuffle=True)
model = GeneralGenerativeAI(vocab_size)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss()




for epoch in range(10):
    for text, audio, image, scene in loader:
        input_type = random.choice(['text', 'audio', 'image', 'scene'])
        output_type = random.choice(['text', 'audio', 'image', 'scene'])

        # Select input data
        if input_type == 'text':
            input_data = text
        elif input_type == 'audio':
            input_data = audio
        elif input_type == 'image':
            input_data = image
        elif input_type == 'scene':
            input_data = scene
        else:
            raise ValueError("Unsupported input type")

        # Select target data
        if output_type == 'text':
            target_data = text
        elif output_type == 'audio':
            target_data = audio
        elif output_type == 'image':
            target_data = image
        elif output_type == 'scene':
            target_data = scene
        else:
            raise ValueError("Unsupported output type")

        output = model(input_data, input_type=input_type, output_type=output_type)

        if output_type == 'text':
            # output: [batch, seq_len, vocab_size] or [batch, vocab_size]
            if output.dim() == 2:
                # If output is [batch, vocab_size], expand to [batch, seq_len, vocab_size]
                output = output.unsqueeze(1).expand(-1, target_data.size(1), -1)
            # CrossEntropyLoss expects [batch, vocab_size, seq_len] and [batch, seq_len]
            if output.shape[:2] != target_data.shape:
                print(f"Skipping batch due to shape mismatch: output {output.shape}, target {target_data.shape}")
                continue
            loss = loss_fn(output.transpose(1, 2), target_data)
        else:
            # Reshape output to match target shape for MSELoss
            if output_type == 'image':
                output = output.view(-1, 64, 64, 3)
            elif output_type == 'audio':
                output = output.view(-1, 16000)
            elif output_type == 'scene':
                output = output.view(-1, 128, 128, 3)
            # Now output and target_data should have the same shape
            if output.shape != target_data.shape:
                print(f"Skipping batch due to shape mismatch: output {output.shape}, target {target_data.shape}")
                continue
            loss = nn.MSELoss()(output, target_data)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}, Input Type: {input_type}, Output Type: {output_type}")
        torch.save(model.state_dict(), 'model_checkpoint.pth')



model.load_state_dict(torch.load('model_checkpoint.pth'))



model.eval()    

def generate_text(prompt):
    tokens = torch.tensor([ord(c) % vocab_size for c in prompt], dtype=torch.long).unsqueeze(0).to(device)
    logits = model(tokens, "text", "text")  # [batch, seq_len, vocab_size]
    token_ids = torch.argmax(logits, dim=-1)  # [batch, seq_len]
    decoded = ''.join([chr((i.item() % 128)) for i in token_ids[0]])  # crude decoding
    return decoded


def generate_image(prompt):
    tokens = torch.tensor([ord(c) % vocab_size for c in prompt]).unsqueeze(0)
    image = model(tokens, "text", "image")  # [batch, 64, 64, 3]
    return image

userinput = input("Enter a start token:")
generate_text(userinput)
generate_image(userinput)
