import torch
from torch.utils.data import Dataset

class CSVDataset(Dataset):
    def __init__(self, data: list, label_col: int):
        self.data = data
        self.num_rows = len(data)
        self.num_features = 0
        if self.num_rows > 0:
            self.num_features = len(data[0]) - 1
        self.label_col = label_col

    def __len__(self) -> int:
        """
        Returns the number of rows.
        """
        return self.num_rows

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns (features, label) as float32 tensors of shapes (D,) and (1,).
        """
        curr_row = [item for i, item in enumerate(self.data[idx]) if i != self.label_col]
        curr_val = self.data[idx][self.label_col]
        feature_tensor = torch.tensor(curr_row, dtype=torch.float32).reshape(self.num_features)
        val_tensor = torch.tensor(curr_val, dtype=torch.float32).reshape(1)
        return (feature_tensor, val_tensor)
