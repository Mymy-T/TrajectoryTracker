import argparse
from convert_2d_to_3d.dataset import TrajectoryReconstructionDataset, DatasetType, collate_func
from convert_2d_to_3d.loss import FullLoss
from convert_2d_to_3d.model import TrajectoryReconstructionNetwork
from convert_2d_to_3d.model_original import OriginalReconstructionNetwork
from convert_2d_to_3d import settings
from convert_2d_to_3d.trainer import evaluate
from convert_2d_to_3d.trajectory_lengths import get_trajectory_lengths, get_length_percentiles
import numpy as np
from torch.utils.data import DataLoader, Subset


def main():
    parser = argparse.ArgumentParser(description="Evaluate the trajectory loss of a model on the validation set split by trajectory length percentiles")
    parser.add_argument("--name", required=True, help="The name of the model. This should be a simple string, without extensions.")
    parser.add_argument("--model-type", required=True, choices=["full", "original"], help="Choose the model type to evaluate (a full model with bounce prediction, or the original model as in the paper).")
    parser.add_argument("--true-bounces", action="store_true", help="If included, evaluate utilizing the true bounce tokens instead of the predicted bounce tokens. Only if model-type is set to full.")
    parser.add_argument("--no-noise", action="store_true", help="If included, the model will be evaluated without noise in the trajectory.")

    args = parser.parse_args()

    if args.model_type == "full":
        model = TrajectoryReconstructionNetwork.load_trained(args.name)

    else:
        if args.true_bounces:
            raise ValueError("--true-bounces won't work when model-type is set to 'original'")
        
        model = OriginalReconstructionNetwork.load_trained(args.name)

    dataset_type = DatasetType.valid
    valid_data = TrajectoryReconstructionDataset(dataset_type, noise_2d=(not args.no_noise))

    lengths = np.array(get_trajectory_lengths(dataset_type)) # Same (row) order as the dataset's indices; (N,) where N is length of entire dataset
    if len(lengths) != len(valid_data):
        raise ValueError("Trajectory lengths and dataset are misaligned")

    p = get_length_percentiles(dataset_type) # (p0, ..., p100)
    num_bins = len(p) - 1
    percentiles = [round(i * 100 / num_bins) for i in range(num_bins + 1)]
    percentile_labels = [f"{percentiles[i]}-{percentiles[i+1]}" for i in range(num_bins)]

    train_config = settings.Training().train_config
    loss_fn = FullLoss(eot_imbalance_weight=train_config.eot_imbalance_weight, loss_weights=train_config.loss_component_weights)

    print(f"Validation trajectory loss by length percentile (model: {args.model_type}/{args.name}, noise: {not args.no_noise})")

    for i, label in enumerate(percentile_labels):

        low, high = p[i], p[i + 1]
        is_last = (i == num_bins - 1)
        in_bin = (lengths >= low) & ((lengths <= high) if is_last else (lengths < high)) # Half-open bins; last bin closed to include the max
        indices = np.nonzero(in_bin)[0].tolist()

        trajectory_loss = evaluate_subset(model, loss_fn, valid_data, indices, args.true_bounces)
        print(f"  {label:>6} pct | lengths {lengths[indices].min():>3}-{lengths[indices].max():>3} | n = {len(indices):>4} | Trajectory Loss: {trajectory_loss:.6f}")

    trajectory_loss = evaluate_subset(model, loss_fn, valid_data, list(range(len(valid_data))), args.true_bounces)
    print(f"  {'all':>6}     | lengths {lengths.min():>3}-{lengths.max():>3} | n = {len(lengths):>4} | Trajectory Loss: {trajectory_loss:.6f}")


def evaluate_subset(model, loss_fn, dataset, indices, true_bounces):

    subset = Subset(dataset, indices)
    running_on_cpu = (settings.device.type == "cpu")
    data_loader = DataLoader(subset, batch_size=len(subset), pin_memory=(not running_on_cpu), collate_fn=collate_func)

    _, loss_components = evaluate(model, loss_fn, data_loader, valid=True, true_bounces=true_bounces, verbose=False)

    return loss_components["Trajectory Loss"]


if __name__ == "__main__":
    main()
