import argparse
from convert_2d_to_3d.dataset import TrajectoryReconstructionDataset, DatasetType, collate_func
from convert_2d_to_3d.loss import compute_classification_metrics
from convert_2d_to_3d.model import FullBounceNetwork
from convert_2d_to_3d.model_utils import ModelType, ClassificationModelType
from convert_2d_to_3d.paths import Paths
from convert_2d_to_3d import settings
import torch
from torch.utils.data import DataLoader

def main():
    parser = argparse.ArgumentParser(description="Evaluate the classification metrics of a bounce model.")
    parser.add_argument("--name", required=True, help="The name of the model. This should be a simple string, without extensions. Loaded from model_saves/bounce/<name>/")
    parser.add_argument("--buffer", default=1, type=int, help="The buffer where a model prediction is still considered to be the same as a label and counted right.")
    parser.add_argument("--dataset", default="valid", choices=["valid", "test"], help="The dataset split to evaluate on.")
    
    args = parser.parse_args()

    name = args.name
    model_path = Paths().model_path(ModelType.BounceModel, name)
    model = FullBounceNetwork()
    state_dict = torch.load(model_path, weights_only=True, map_location=torch.device(settings.device))
    model.load_state_dict(state_dict)

    model.to(settings.device)

    data = TrajectoryReconstructionDataset(DatasetType(args.dataset), noise_2d=True)
    running_on_cpu = (settings.device.type == "cpu")
    data_loader = DataLoader(data, batch_size=settings.Training().train_config.batch_size, pin_memory=(not running_on_cpu), collate_fn=collate_func)

    accuracy, precision, recall, f1 = compute_classification_metrics(model, data_loader, args.buffer, ClassificationModelType.BounceNetwork)

    print(f"Accuracy: {100 * accuracy:.4f}%")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1: {f1:.4f}")



if __name__ == "__main__":
    main()