"""Optional PyTorch module; sequence storage belongs to data adapters."""
from copy import deepcopy
import random

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import Dataset, DataLoader

class TabularRows(Dataset):
    """Keep encoded sparse matrices on CPU and densify only individual rows."""
    def __init__(self, features, target):
        self.features = features.tocsr() if hasattr(features, "tocsr") else np.asarray(features)
        self.target = np.asarray(target)
        if self.features.shape[0] != len(self.target):
            raise ValueError("Feature and target row counts differ")

    def __len__(self):
        return len(self.target)

    def __getitem__(self, index):
        row = self.features[index]
        if hasattr(row, "toarray"):
            row = row.toarray().reshape(-1)
        return {"x": torch.as_tensor(row, dtype=torch.float32), "y": self.target[index]}

def mlp_loaders(preprocessor, train_X, train_y, inner_X, inner_y, *, batch_size, seed):
    train = TabularRows(preprocessor.fit_transform(train_X), train_y)
    inner = TabularRows(preprocessor.transform(inner_X), inner_y)
    generator = torch.Generator().manual_seed(seed)
    return (DataLoader(train, batch_size=batch_size, shuffle=True, generator=generator),
            DataLoader(inner, batch_size=batch_size, shuffle=False))

class SequenceModel(nn.Module):
    def __init__(self, input_size, hidden, layers, dropout, static_size, outputs):
        super().__init__()
        self.encoder = nn.LSTM(input_size, hidden, layers, batch_first=True,
                               dropout=dropout if layers > 1 else 0)
        self.head = nn.Linear(hidden + static_size, outputs)

    def forward(self, x, lengths, static):
        if lengths.ndim != 1 or lengths.numel() != x.shape[0] or not ((lengths > 0) & (lengths <= x.shape[1])).all():
            raise ValueError("Invalid sequence lengths")
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.encoder(packed)
        return self.head(torch.cat((hidden[-1], static), dim=1))

class Neural:
    def __init__(self, task, architecture, *, input_size, static_size=0, hidden=(64,),
                 layers=1, dropout=0.1, activation="relu", lr=0.001, weight_decay=0.0,
                 epochs=20, patience=4, batch_size=128, sequence_length=None,
                 device="cpu", seed=42, mixed_precision=False, classes=3):
        if task not in {"regression", "classification"} or architecture not in {"mlp", "lstm"}:
            raise ValueError("Unknown neural configuration")
        if mixed_precision and not device.startswith("cuda"):
            raise ValueError("Mixed precision requires CUDA")
        if min(epochs, patience, batch_size, input_size, layers) < 1 or not hidden or min(hidden) < 1:
            raise ValueError("Invalid sizing")
        self.config = {k: v for k, v in locals().items() if k not in {"self", "__class__"}}
        self.task, self.architecture, self.device = task, architecture, torch.device(device)
        self.epochs, self.patience, self.batch_size = epochs, patience, batch_size
        self.sequence_length, self.mixed_precision = sequence_length, mixed_precision
        self.classes = classes
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        outputs = 1 if task == "regression" else classes
        if architecture == "lstm":
            self.model = SequenceModel(input_size, hidden[0], layers, dropout, static_size, outputs)
        else:
            act = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}[activation]
            previous = input_size
            modules = []
            for width in hidden:
                modules.extend((nn.Linear(previous, width), act(), nn.Dropout(dropout)))
                previous = width
            self.model = nn.Sequential(*modules, nn.Linear(previous, outputs))
        self.model.to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scaler = torch.amp.GradScaler("cuda", enabled=mixed_precision)

    def forward_batch(self, batch):
        x = batch["x"].to(self.device, dtype=torch.float32)
        if self.architecture == "mlp":
            return self.model(x)
        lengths = batch["lengths"]
        if self.sequence_length is not None and x.shape[1] > self.sequence_length:
            raise ValueError("Batch exceeds declared length")
        return self.model(x, lengths, batch["static"].to(self.device, dtype=torch.float32))

    def loss(self, batch, logits, weights):
        labels = batch["y"].to(self.device)
        if self.task == "regression":
            return nn.functional.l1_loss(logits.squeeze(-1), labels.float())
        return nn.functional.cross_entropy(logits, labels.long(), weight=weights)

    def fit(self, train, inner_validation, class_counts=None, checkpoint=None):
        # Loaders come from a purged INNER split. Outer scoring stays external.
        if inner_validation is None:
            raise ValueError("Chronological inner validation is required")
        weights = None
        if class_counts is not None:
            counts = torch.as_tensor(class_counts, device=self.device, dtype=torch.float32)
            if self.task != "classification" or counts.shape != (self.classes,) or (counts <= 0).any():
                raise ValueError("Class counts must come from valid training labels")
            weights = counts.sum() / (len(counts) * counts)
        best, best_state, wait = float("inf"), None, 0
        for epoch in range(self.epochs):
            self.model.train()
            for batch in train:
                self.optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=self.device.type, enabled=self.mixed_precision):
                    value = self.loss(batch, self.forward_batch(batch), weights)
                if not torch.isfinite(value):
                    raise ValueError("Non-finite training loss")
                self.scaler.scale(value).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            self.model.eval()
            total, count = 0.0, 0
            with torch.inference_mode():
                for batch in inner_validation:
                    n = len(batch["y"])
                    total += self.loss(batch, self.forward_batch(batch), None).item() * n
                    count += n
            if not count or not np.isfinite(total):
                raise ValueError("Invalid inner validation loss")
            if total / count < best:
                best, wait = total / count, 0
                self.best_epoch_ = epoch + 1
                best_state = deepcopy(self.model.state_dict())
                if checkpoint:
                    self.save(checkpoint)
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.model.load_state_dict(best_state)
        return self

    def refit_epochs(self, train, epochs):
        """Fixed regression budget selected on a separate chronological inner holdout."""
        if self.task != "regression" or not 1 <= epochs <= self.epochs:
            raise ValueError("Invalid fixed regression budget")
        self.model.train()
        for _ in range(epochs):
            for batch in train:
                self.optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=self.device.type, enabled=self.mixed_precision):
                    loss = self.loss(batch, self.forward_batch(batch), None)
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite refit loss")
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
        return self

    def predict(self, loader):
        self.model.eval()
        with torch.inference_mode():
            prediction = torch.cat([self.forward_batch(batch).cpu() for batch in loader])
        if self.task == "regression":
            return {"prediction": prediction.squeeze(-1).numpy()}
        return {"prediction": prediction.argmax(dim=1).numpy(),
                "predict_proba": prediction.softmax(dim=1).numpy(),
                "decision_function": prediction.numpy(), "classes": list(range(self.classes))}

    def save(self, path):
        torch.save({"config": self.config, "weights": self.model.state_dict()}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        artifact = torch.load(path, weights_only=True, map_location="cpu")
        model = cls(**(artifact["config"] | {"device": device, "mixed_precision": False}))
        model.model.load_state_dict(artifact["weights"])
        return model
